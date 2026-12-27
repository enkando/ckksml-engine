//! The operations that end with a division, with vectors: sums of products, weighted sums and rotations.
//!
//! A row of the result needs its own row of the inputs, the coefficients of the switched polynomial and the rows that the
//! division removes. So the removed rows come first, and then each remaining row is finished in one go, without leaving
//! the cache of one core. Values stay floating-point integers from the first step to the last. The results are those of
//! the operations with integers in [`super::cipher`], for processors without the instructions.

use std::ops::Range;

use rayon::prelude::*;

use super::cipher::{Ciphertext, Weight, vector_rows};
use super::context::{Context, Divider};
use super::convert::{Converter, Prepare, convert};
use super::keys::SwitchKey;
use super::memory::Rows;
use crate::ntt::{Vector, load};
use crate::simd::{Factors, Kernel, LANES, Lanes, Prime, Sink, run};

/// A digit of a polynomial: its coefficients, ready for [`convert`].
struct Digit<'a> {
    rows: Range<usize>,
    converter: &'a Converter,
    prepared: Rows<f64>,
}

/// Rows added to a component after the division, times a factor for each prime.
type Extra<'a> = Option<(&'a [u64], &'a (dyn Fn(usize) -> u64 + Sync))>;

impl Context {
    /// Whether the operations of this module can run.
    pub(super) fn has_vectors(&self) -> bool {
        self.tables()[0].vector().is_some()
    }

    fn vector(&self, table: usize) -> &Vector {
        self.tables()[table].vector().expect("only called after has_vectors")
    }

    /// `x` rotated before its slots are permuted: `x.c1` times the secret of the key, under the new one, plus `x.c0`.
    pub(super) fn switch_with_vectors(&self, x: &Ciphertext, key: &SwitchKey) -> [Rows; 2] {
        key.expand(self);
        let count = self.count(x.level);
        let digits = self.decompose(&x.c1, count);
        let sums = |row: usize, buffer: &mut [f64], s: [&mut [f64]; 2]| {
            self.times_key(&digits, &x.c1, row, count, key, buffer, s);
        };
        self.divide_sums(&self.lower, count, count, sums, [Some((&x.c0, &|_| 1)), None])
    }

    /// `d[0] + d[1] s + d[2] s^2` as a ciphertext, divided by the prime of the level.
    pub(super) fn relinearize_with_vectors(&self, d: [&[u64]; 3], level: usize, key: &SwitchKey) -> [Rows; 2] {
        key.expand(self);
        let (n, count) = (self.size(), self.count(level));
        let (kept, digits) = (count - 1, self.decompose(d[2], count));
        let sums = |row: usize, buffer: &mut [f64], s: [&mut [f64]; 2]| {
            let [s0, s1] = s;
            self.times_key(&digits, d[2], row, count, key, buffer, [&mut *s0, &mut *s1]);
            if row == kept {
                let factor = self.special_product()[row].w;
                for (s, d) in [s0, s1].into_iter().zip(d) {
                    run(AddMultiple { q: self.vector(row).prime(), factor, x: &d[row * n..(row + 1) * n], s });
                }
            }
        };
        // the special primes divide these rows exactly
        let inverse = |i: usize| self.rescale[level - 1].inverses[i].w;
        let extra = [Some((d[0], &inverse as _)), Some((d[1], &inverse as _))];
        self.divide_sums(&self.lower_and_rescale[level - 1], kept, count, sums, extra)
    }

    /// The sum of the terms times their weights, divided by the prime of the level. `numbers` are the weights that are
    /// numbers, times the scale that they need.
    pub(super) fn weighted_sum_with_vectors(
        &self,
        terms: &[(&Ciphertext, Weight)],
        numbers: &[i128],
        level: usize,
    ) -> [Rows; 2] {
        let count = self.count(level);
        let sums = |i: usize, _: &mut [f64], s: [&mut [f64]; 2]| {
            let transformed = self.transformed_rows(terms, i);
            let rows = self.weighted_row(terms, numbers, i, &transformed);
            run(WeightedSum { q: self.vector(i).prime(), terms: &rows, s });
        };
        self.divide_sums(&self.rescale[level - 1], count - 1, count, sums, [None, None])
    }

    /// Row `i` of the terms of a weighted sum.
    fn weighted_row<'a>(
        &self,
        terms: &[(&'a Ciphertext, Weight<'a>)],
        numbers: &[i128],
        i: usize,
        transformed: &'a [u64],
    ) -> Vec<WeightedRow<'a>> {
        let (n, m) = (self.size(), self.tables()[i].modulus());
        let at = i * n..(i + 1) * n;
        let vectors = vector_rows(terms, transformed, i, n);
        let mut rows = Vec::with_capacity(terms.len());
        for (((x, _), &number), vector) in terms.iter().zip(numbers).zip(vectors) {
            rows.push(WeightedRow {
                x: [Row::new(&x.c0, &at), Row::new(&x.c1, &at)],
                number: m.from_integer(number),
                vector: vector.map(|w| Row(w.as_chunks().0)),
            });
        }
        rows
    }

    /// The sums of `x0 y0`, `x0 y1 + x1 y0` and `x1 y1` over the products, with the terms of a weighted sum added to the
    /// first two.
    pub(super) fn products_with_vectors(
        &self,
        products: &[(&Ciphertext, &Ciphertext)],
        terms: &[(&Ciphertext, Weight)],
        numbers: &[i128],
        count: usize,
    ) -> [Rows; 3] {
        let n = self.size();
        let mut d = [(); 3].map(|()| Rows::unspecified(count * n));
        let [d0, d1, d2] = &mut d;
        let rows = d0.par_chunks_exact_mut(n).zip(d1.par_chunks_exact_mut(n)).zip(d2.par_chunks_exact_mut(n));
        rows.enumerate().for_each_init(
            || Rows::unspecified(2 * n),
            |buffer, (i, ((d0, d1), d2))| {
                let at = i * n..(i + 1) * n;
                let mut rows = Vec::with_capacity(products.len());
                for (x, y) in products {
                    rows.push([&x.c0, &x.c1, &y.c0, &y.c1].map(|rows| Row::new(rows, &at)));
                }
                let q = self.vector(i).prime();
                let (s0, s1) = buffer.split_at_mut(n);
                s0.fill(0.0);
                s1.fill(0.0);
                let transformed = self.transformed_rows(terms, i);
                let terms = self.weighted_row(terms, numbers, i, &transformed);
                run(WeightedSum { q, terms: &terms, s: [&mut *s0, &mut *s1] });
                run(TensorProducts { q, terms: &rows, start: [s0, s1], out: [d0, d1, d2] });
            },
        );
        d
    }

    /// The digits of a polynomial with `count` transformed rows.
    fn decompose(&self, d: &[u64], count: usize) -> Vec<Digit<'_>> {
        let digit = |rows: Range<usize>| {
            let converter = self.raise(&rows);
            let prepared = self.prepare(converter, rows.len(), |k, x| {
                run(Load(x, &d[(rows.start + k) * self.size()..]));
                rows.start + k
            });
            Digit { rows, converter, prepared }
        };
        self.digits(count).into_par_iter().map(digit).collect()
    }

    /// `s` += the digits of `d` times their parts of the key, in one row.
    #[allow(clippy::too_many_arguments)]
    fn times_key(
        &self,
        digits: &[Digit],
        d: &[u64],
        row: usize,
        count: usize,
        key: &SwitchKey,
        buffer: &mut [f64],
        s: [&mut [f64]; 2],
    ) {
        let (n, i, k) = (self.size(), self.table_of_row(row, count), key.row(row, count));
        let [s0, s1] = s;
        for (j, (digit, part)) in digits.iter().zip(&key.parts).enumerate() {
            run(Accumulate {
                table: self.vector(i),
                digit: (&digit.prepared, digit.converter.factors(i)),
                own: digit.rows.contains(&row).then(|| &d[row * n..(row + 1) * n]),
                x: &mut *buffer,
                products: Products {
                    q: self.vector(i).prime(),
                    key: [&part.b[k * n..(k + 1) * n], &part.a()[k * n..(k + 1) * n]],
                    sums: [&mut *s0, &mut *s1],
                    reduce: j % 4 == 3 || j + 1 == digits.len(),
                },
            });
        }
    }

    /// Two polynomials, given by the function that adds each of their rows to zeros, divided by the primes that
    /// `divider` removes, plus `extra`. The rows are those of `count` primes and then of the special ones, and the first
    /// `kept` stay.
    fn divide_sums(
        &self,
        divider: &Divider,
        kept: usize,
        count: usize,
        sums: impl Fn(usize, &mut [f64], [&mut [f64]; 2]) + Sync,
        extra: [Extra; 2],
    ) -> [Rows; 2] {
        let (n, removed) = (self.size(), divider.converter.count());
        let rows: Vec<[Rows<f64>; 2]> = (0..removed)
            .into_par_iter()
            .map_init(
                || Rows::unspecified(n),
                |buffer, k| {
                    let (mut s0, mut s1) = (Rows::zeros(n), Rows::zeros(n));
                    sums(kept + k, buffer, [&mut s0, &mut s1]);
                    [s0, s1]
                },
            )
            .collect();
        let prepare = |side: usize| {
            self.prepare(&divider.converter, removed, |k, x| {
                x.copy_from_slice(&rows[k][side]);
                self.table_of_row(kept + k, count)
            })
        };
        let rest: [Rows<f64>; 2] = rayon::join(|| prepare(0), || prepare(1)).into();
        let (mut c0, mut c1) = (Rows::unspecified(kept * n), Rows::unspecified(kept * n));
        c0.par_chunks_exact_mut(n).zip(c1.par_chunks_exact_mut(n)).enumerate().for_each_init(
            || Rows::unspecified(3 * n),
            |buffer, (i, (c0, c1))| {
                let (buffer, s) = buffer.split_at_mut(n);
                let (s0, s1) = s.split_at_mut(n);
                s0.fill(0.0);
                s1.fill(0.0);
                sums(i, buffer, [&mut *s0, &mut *s1]);
                for (((s, rest), extra), out) in [s0, s1].into_iter().zip(&rest).zip(extra).zip([c0, c1]) {
                    run(Finish {
                        table: self.vector(i),
                        rest: (rest, divider.converter.factors(i)),
                        x: &mut *buffer,
                        end: Quotient {
                            q: self.vector(i).prime(),
                            inverse: divider.inverses[i].w,
                            s,
                            extra: extra.map(|(rows, factor)| (&rows[i * n..(i + 1) * n], factor(i))),
                            out,
                        },
                    });
                }
            },
        );
        [c0, c1]
    }

    /// Rows for [`convert`], from the `count` transformed rows that `fill` writes. It returns the table of the row.
    fn prepare(
        &self,
        converter: &Converter,
        count: usize,
        fill: impl Fn(usize, &mut [f64]) -> usize + Sync,
    ) -> Rows<f64> {
        let n = self.size();
        let mut rows = Rows::unspecified((count + 1) * n);
        rows[..count * n].par_chunks_exact_mut(n).enumerate().for_each_init(
            || Rows::unspecified(n),
            |x, (k, out)| {
                let table = fill(k, x);
                run(Coefficients { table: self.vector(table), scale: converter.inverse(k), x, out });
            },
        );
        run(Prepare { converter, rows: &mut rows });
        rows
    }
}

/// One row of a polynomial, by vectors.
#[derive(Clone, Copy)]
struct Row<'a>(&'a [[u64; LANES]]);

impl<'a> Row<'a> {
    fn new(rows: &'a [u64], at: &Range<usize>) -> Self {
        Self(rows[at.clone()].as_chunks().0)
    }

    #[inline(always)]
    fn get<L: Lanes>(self, i: usize) -> L {
        L::from_residues(&self.0[i])
    }
}

/// Vectors of each term that are read in a row, so that sums stay in the fastest cache.
const BLOCK: usize = 32;

struct WeightedRow<'a> {
    x: [Row<'a>; 2],
    number: u64,
    vector: Option<Row<'a>>,
}

/// `s` += the terms times their weights. Each product is at most 0.75 q in absolute value.
struct WeightedSum<'a> {
    q: Prime,
    terms: &'a [WeightedRow<'a>],
    s: [&'a mut [f64]; 2],
}

impl Kernel for WeightedSum<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        let q = self.q.splat::<L>();
        let [s0, s1] = self.s.map(|s| s.as_chunks_mut::<LANES>().0);
        for start in (0..s0.len()).step_by(BLOCK) {
            let block = start..(start + BLOCK).min(s0.len());
            for (k, term) in self.terms.iter().enumerate() {
                let reduce = k % 8 == 7 || k + 1 == self.terms.len();
                let factor = self.q.factor::<L>(term.number);
                for i in block.clone() {
                    for (s, x) in [&mut s0[i], &mut s1[i]].into_iter().zip(term.x) {
                        let x = x.get::<L>(i);
                        let product = match term.vector {
                            Some(w) => x.mul(w.get(i), q),
                            None => x.mul_factor(factor, q),
                        };
                        let sum = L::load(s).add(product);
                        if reduce { sum.reduce(q) } else { sum }.store(s);
                    }
                }
            }
        }
    }
}

/// The three sums of products of two ciphertexts, for terms `[x0, x1, y0, y1]`. The first two begin with reduced
/// values.
struct TensorProducts<'a> {
    q: Prime,
    terms: &'a [[Row<'a>; 4]],
    start: [&'a [f64]; 2],
    out: [&'a mut [u64]; 3],
}

impl Kernel for TensorProducts<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        let q = self.q.splat::<L>();
        let [start0, start1] = self.start.map(|s| s.as_chunks().0);
        let [d0, d1, d2] = self.out.map(|d| d.as_chunks_mut::<LANES>().0);
        for start in (0..d0.len()).step_by(BLOCK) {
            let block = start..(start + BLOCK).min(d0.len());
            let mut sums = [[L::splat(0.0); 3]; BLOCK];
            for (s, i) in sums.iter_mut().zip(block.clone()) {
                (s[0], s[1]) = (L::load(&start0[i]), L::load(&start1[i]));
            }
            for (k, term) in self.terms.iter().enumerate() {
                for (s, i) in sums.iter_mut().zip(block.clone()) {
                    let [x0, x1] = [term[0].get::<L>(i), term[1].get::<L>(i)];
                    let [y0, y1] = [term[2].get::<L>(i), term[3].get::<L>(i)];
                    // each product is at most 0.75 q in absolute value
                    s[0] = s[0].add(x0.mul(y0, q));
                    s[1] = s[1].add(x0.mul(y1, q)).add(x1.mul(y0, q));
                    s[2] = s[2].add(x1.mul(y1, q));
                    if k % 4 == 3 {
                        *s = [s[0].reduce(q), s[1].reduce(q), s[2].reduce(q)];
                    }
                }
            }
            for (s, i) in sums.iter().zip(block) {
                s[0].canonical(q).to_residues(&mut d0[i]);
                s[1].canonical(q).to_residues(&mut d1[i]);
                s[2].canonical(q).to_residues(&mut d2[i]);
            }
        }
    }
}

/// The transform of an integer polynomial, minus a product, plus another one with a factor. See
/// [`Context::transform`].
pub(super) struct Transform<'a> {
    pub(super) table: &'a Vector,
    pub(super) words: &'a [f64],
    /// What the words count, modulo the prime.
    pub(super) powers: [u64; 3],
    pub(super) x: &'a mut [f64],
    pub(super) product: Option<[&'a [u64]; 2]>,
    pub(super) plain: Option<(&'a [u64], u64)>,
    pub(super) out: &'a mut [u64],
}

impl Kernel for Transform<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        let q = self.table.prime().splat::<L>();
        let (low, high) = self.words.split_at(self.x.len());
        for (i, (x, low)) in self.x.as_chunks_mut().0.iter_mut().zip(low.as_chunks().0).enumerate() {
            let mut sum = L::load(low);
            for (words, &power) in high.chunks_exact(self.out.len()).zip(&self.powers[1..]) {
                let words = L::load(&words.as_chunks().0[i]);
                sum = sum.add(words.mul_factor(self.table.prime().factor(power), q));
            }
            sum.reduce(q).store(x);
        }
        let end = Masked { q: self.table.prime(), product: self.product, plain: self.plain, out: self.out };
        self.table.forward::<L>(self.x, end);
    }
}

struct Masked<'a> {
    q: Prime,
    product: Option<[&'a [u64]; 2]>,
    plain: Option<(&'a [u64], u64)>,
    out: &'a mut [u64],
}

impl<L: Lanes> Sink<[L; 8]> for Masked<'_> {
    #[inline(always)]
    fn put(&mut self, b: usize, x: [L; 8]) {
        let q = self.q.splat::<L>();
        for (j, mut x) in x.into_iter().enumerate() {
            let i = 8 * b + j;
            if let Some([a, s]) = self.product {
                x = x.sub(L::from_residues(&a.as_chunks().0[i]).mul(L::from_residues(&s.as_chunks().0[i]), q));
            }
            if let Some((t, factor)) = self.plain {
                x = x.add(L::from_residues(&t.as_chunks().0[i]).mul_factor(self.q.factor(factor), q));
            }
            x.canonical(q).to_residues(&mut self.out.as_chunks_mut().0[i]);
        }
    }
}

struct Load<'a>(&'a mut [f64], &'a [u64]);

impl Kernel for Load<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        load::<L>(self.0, self.1);
    }
}

/// `out` = the coefficients of the transformed `x`, times a factor.
struct Coefficients<'a> {
    table: &'a Vector,
    scale: u64,
    x: &'a mut [f64],
    out: &'a mut [f64],
}

impl Kernel for Coefficients<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        self.table.inverse::<L>(self.x, self.scale, Store(self.out));
    }
}

struct Store<'a>(&'a mut [f64]);

impl<L: Lanes> Sink<L> for Store<'_> {
    #[inline(always)]
    fn put(&mut self, i: usize, x: L) {
        x.store(&mut self.0.as_chunks_mut().0[i]);
    }
}

/// `s` += a digit of the switched polynomial times its part of the key, modulo one prime.
struct Accumulate<'a> {
    table: &'a Vector,
    digit: (&'a [f64], &'a Factors),
    /// The transformed digit itself, when the prime is one of its own.
    own: Option<&'a [u64]>,
    x: &'a mut [f64],
    products: Products<'a>,
}

impl Kernel for Accumulate<'_> {
    #[inline(always)]
    fn call<L: Lanes>(mut self) {
        if let Some(own) = self.own {
            for (i, x) in own.as_chunks().0.iter().enumerate() {
                self.products.put(i, L::from_residues(x));
            }
            return;
        }
        convert::<L>(self.digit, self.x, self.table.prime().splat());
        self.table.forward::<L>(self.x, self.products);
    }
}

/// Adds the products of its values with two rows. A product is at most 1.5 q in absolute value, so `reduce` is needed
/// after four of them, and at the end.
struct Products<'a> {
    q: Prime,
    key: [&'a [u64]; 2],
    sums: [&'a mut [f64]; 2],
    reduce: bool,
}

impl<L: Lanes> Sink<L> for Products<'_> {
    #[inline(always)]
    fn put(&mut self, i: usize, x: L) {
        let q = self.q.splat();
        for (s, key) in self.sums.iter_mut().zip(self.key) {
            let s = &mut s.as_chunks_mut().0[i];
            let sum = L::load(s).add(x.mul(L::from_residues(&key.as_chunks().0[i]), q));
            if self.reduce { sum.reduce(q) } else { sum }.store(s);
        }
    }
}

impl<L: Lanes> Sink<[L; 8]> for Products<'_> {
    #[inline(always)]
    fn put(&mut self, b: usize, x: [L; 8]) {
        for (j, x) in x.into_iter().enumerate() {
            self.put(8 * b + j, x);
        }
    }
}

/// `s` += `x * factor`.
struct AddMultiple<'a> {
    q: Prime,
    factor: u64,
    x: &'a [u64],
    s: &'a mut [f64],
}

impl Kernel for AddMultiple<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        let (q, factor) = (self.q.splat::<L>(), self.q.factor(self.factor));
        for (s, x) in self.s.as_chunks_mut().0.iter_mut().zip(self.x.as_chunks().0) {
            L::load(s).add(L::from_residues(x).mul_factor(factor, q)).store(s);
        }
    }
}

/// `out = (s - rest) * inverse + extra * factor`, where `rest` is converted from the removed primes.
struct Finish<'a> {
    table: &'a Vector,
    rest: (&'a [f64], &'a Factors),
    x: &'a mut [f64],
    end: Quotient<'a>,
}

impl Kernel for Finish<'_> {
    #[inline(always)]
    fn call<L: Lanes>(self) {
        convert::<L>(self.rest, self.x, self.table.prime().splat());
        self.table.forward::<L>(self.x, self.end);
    }
}

struct Quotient<'a> {
    q: Prime,
    inverse: u64,
    s: &'a [f64],
    extra: Option<(&'a [u64], u64)>,
    out: &'a mut [u64],
}

impl<L: Lanes> Sink<[L; 8]> for Quotient<'_> {
    #[inline(always)]
    fn put(&mut self, b: usize, x: [L; 8]) {
        let q = self.q.splat::<L>();
        for (j, x) in x.into_iter().enumerate() {
            let i = 8 * b + j;
            let mut value = L::load(&self.s.as_chunks().0[i]).sub(x).mul_factor(self.q.factor(self.inverse), q);
            if let Some((rows, factor)) = self.extra {
                let extra = L::from_residues(&rows.as_chunks().0[i]);
                value = value.add(extra.mul_factor(self.q.factor(factor), q));
            }
            value.canonical(q).to_residues(&mut self.out.as_chunks_mut().0[i]);
        }
    }
}
