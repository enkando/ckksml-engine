//! Whole computations, recorded first and run together.
//!
//! One operation at a time leaves most cores idle: a polynomial has few rows to share between them. A recorded program
//! shows which operations do not depend on one another, and those run at the same time. The results are the same bits
//! as one operation after the other.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::cipher::{Ciphertext, Error, Weight};
use super::constant::{Constant, Constants};
use super::context::Context;
use super::keys::EvaluationKeys;

/// Operations that run at the same time, at most. A thread that waits inside one can start another on its stack, so this
/// also bounds the depth of the stacks.
const MOST: usize = 32;

/// A public weight of a recorded sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Factor {
    /// The same weight for every slot.
    Number(f64),
    /// The number of a public vector of the program.
    Vector(usize),
}

/// An operation. Its operands are earlier values of the program.
#[derive(Clone, Debug)]
enum Step {
    Input(usize),
    Sum { products: Vec<(usize, usize)>, terms: Vec<(usize, Factor)>, level: usize },
    Add(usize, usize),
    Sub(usize, usize),
    Neg(usize),
    AddNumber(usize, f64),
    AddPlain(usize, usize),
    SubPlain(usize, usize),
    Rotate(usize, usize),
}

impl Step {
    fn operands(&self) -> Vec<usize> {
        match self {
            Self::Input(_) => vec![],
            Self::Sum { products, terms, .. } => {
                let factors = products.iter().flat_map(|&(x, y)| [x, y]);
                factors.chain(terms.iter().map(|&(x, _)| x)).collect()
            }
            &(Self::Add(x, y) | Self::Sub(x, y)) => vec![x, y],
            &(Self::Neg(x)
            | Self::AddNumber(x, _)
            | Self::AddPlain(x, _)
            | Self::SubPlain(x, _)
            | Self::Rotate(x, _)) => vec![x],
        }
    }

    /// The public vectors that it reads.
    fn constants(&self) -> Vec<usize> {
        match self {
            Self::Sum { terms, .. } => {
                let vector = |(_, w): &(usize, Factor)| if let Factor::Vector(p) = w { Some(*p) } else { None };
                terms.iter().filter_map(vector).collect()
            }
            &(Self::AddPlain(_, p) | Self::SubPlain(_, p)) => vec![p],
            _ => vec![],
        }
    }
}

/// A recorded computation. Values and public vectors are numbered in the order in which they were added.
#[derive(Clone, Debug, Default)]
pub struct Program {
    steps: Vec<Step>,
    levels: Vec<usize>,
    inputs: usize,
    /// The levels of the public vectors.
    plains: Vec<usize>,
}

impl Program {
    /// An empty program.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of values.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The level of a value.
    pub fn level(&self, x: usize) -> usize {
        self.levels[x]
    }

    fn push(&mut self, step: Step, level: usize) -> usize {
        self.steps.push(step);
        self.levels.push(level);
        self.steps.len() - 1
    }

    /// The next ciphertext given to `Context::run`.
    pub fn input(&mut self, level: usize) -> usize {
        self.inputs += 1;
        self.push(Step::Input(self.inputs - 1), level)
    }

    /// The next public vector given to `Context::run`.
    pub fn plain(&mut self, level: usize) -> usize {
        self.plains.push(level);
        self.plains.len() - 1
    }

    /// `Context::sum`: products and weighted terms, computed at `level`.
    pub fn sum(
        &mut self,
        products: Vec<(usize, usize)>,
        terms: Vec<(usize, Factor)>,
        level: usize,
    ) -> Result<usize, Error> {
        let step = Step::Sum { products, terms, level };
        if level == 0 || step.operands().iter().any(|&x| self.levels[x] < level) {
            return Err(Error::NoLevelLeft);
        }
        let Step::Sum { terms, .. } = &step else { unreachable!("it was just built") };
        let same = |&(x, w): &(usize, Factor)| match w {
            Factor::Number(_) => true,
            Factor::Vector(p) => self.plains[p] == level && self.levels[x] == level,
        };
        if !terms.iter().all(same) {
            return Err(Error::OtherLevel);
        }
        Ok(self.push(step, level - 1))
    }

    /// `x + y`.
    pub fn add(&mut self, x: usize, y: usize) -> usize {
        self.push(Step::Add(x, y), self.levels[x].min(self.levels[y]))
    }

    /// `x - y`.
    pub fn sub(&mut self, x: usize, y: usize) -> usize {
        self.push(Step::Sub(x, y), self.levels[x].min(self.levels[y]))
    }

    /// `-x`.
    pub fn neg(&mut self, x: usize) -> usize {
        self.push(Step::Neg(x), self.levels[x])
    }

    /// `x + value`.
    pub fn add_number(&mut self, x: usize, value: f64) -> usize {
        self.push(Step::AddNumber(x, value), self.levels[x])
    }

    /// `x + p`, with `p` encoded at the level of `x`.
    pub fn add_plain(&mut self, x: usize, p: usize) -> Result<usize, Error> {
        self.with_plain(Step::AddPlain(x, p), x, p)
    }

    /// `x - p`, with `p` encoded at the level of `x`.
    pub fn sub_plain(&mut self, x: usize, p: usize) -> Result<usize, Error> {
        self.with_plain(Step::SubPlain(x, p), x, p)
    }

    fn with_plain(&mut self, step: Step, x: usize, p: usize) -> Result<usize, Error> {
        if self.plains[p] == self.levels[x] { Ok(self.push(step, self.levels[x])) } else { Err(Error::OtherLevel) }
    }

    /// The slots of `x` rotated to the left by `k` positions.
    pub fn rotate(&mut self, x: usize, k: usize) -> usize {
        self.push(Step::Rotate(x, k), self.levels[x])
    }
}

/// A value while others need it.
enum Held<'a> {
    Input(&'a Ciphertext),
    Computed(Arc<Ciphertext>),
}

impl Deref for Held<'_> {
    type Target = Ciphertext;

    fn deref(&self) -> &Ciphertext {
        match self {
            Self::Input(x) => x,
            Self::Computed(x) => x,
        }
    }
}

/// What changes while a program runs.
struct State {
    /// Operations whose operands are computed. The first recorded goes first, which keeps few values in memory.
    ready: BinaryHeap<Reverse<usize>>,
    /// For each operation, the operands that are not computed yet.
    missing: Vec<usize>,
    /// For each value, the operations that have not read it yet, and one more for a result of the program.
    readers: Vec<usize>,
    values: Vec<Option<Arc<Ciphertext>>>,
    running: usize,
    error: Option<Error>,
}

/// A program that runs.
struct Run<'a> {
    context: &'a Context,
    keys: &'a EvaluationKeys,
    program: &'a Program,
    inputs: &'a [&'a Ciphertext],
    constants: Constants<'a>,
    stop: &'a AtomicBool,
    /// For each value, the operations that read it.
    followers: Vec<Vec<usize>>,
    most: usize,
    state: Mutex<State>,
}

impl<'a> Run<'a> {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts operations until enough of them run.
    fn start<'s>(&'s self, scope: &rayon::Scope<'s>, state: &mut State) {
        while state.error.is_none() && state.running < self.most {
            let Some(Reverse(i)) = state.ready.pop() else { break };
            state.running += 1;
            let operands = self.program.steps[i].operands();
            let operands: Vec<_> = operands.into_iter().map(|x| (x, self.held(state, x))).collect();
            scope.spawn(move |scope| self.finish(scope, i, operands));
        }
    }

    fn held(&self, state: &State, x: usize) -> Held<'a> {
        match self.program.steps[x] {
            Step::Input(k) => Held::Input(self.inputs[k]),
            _ => Held::Computed(state.values[x].clone().expect("a value stays while an operation needs it")),
        }
    }

    /// Computes one operation, then starts those that were waiting for it.
    fn finish<'s>(&'s self, scope: &rayon::Scope<'s>, i: usize, operands: Vec<(usize, Held<'a>)>) {
        let stopped = self.stop.load(Ordering::Relaxed);
        let result = if stopped { Err(Error::Stopped) } else { self.compute(i, &operands) };
        let read: Vec<usize> = operands.iter().map(|(x, _)| *x).collect();
        drop(operands);
        self.program.steps[i].constants().into_iter().for_each(|p| self.constants.read(p));
        let mut unused = Vec::new(); // dropped after the lock
        let mut state = self.state();
        state.running -= 1;
        for x in read {
            state.readers[x] -= 1;
            if state.readers[x] == 0 {
                unused.push(state.values[x].take());
            }
        }
        match result {
            Err(error) => state.error = Some(state.error.unwrap_or(error)),
            Ok(value) => {
                state.values[i] = Some(Arc::new(value));
                for &j in &self.followers[i] {
                    state.missing[j] -= 1;
                    if state.missing[j] == 0 {
                        state.ready.push(Reverse(j));
                    }
                }
            }
        }
        self.start(scope, &mut state);
        drop(state);
        drop(unused);
    }

    fn compute(&self, i: usize, operands: &[(usize, Held)]) -> Result<Ciphertext, Error> {
        let c = self.context;
        let x = |k: usize| -> &Ciphertext { &operands[k].1 };
        match &self.program.steps[i] {
            Step::Input(_) => unreachable!("the inputs are not computed"),
            Step::Sum { products, terms, level } => {
                // the same value must have the same address: a square costs less than a product
                let at = |v: usize| -> &Ciphertext {
                    &operands.iter().find(|(o, _)| *o == v).expect("each operand is there").1
                };
                let products: Vec<_> = products.iter().map(|&(x, y)| (at(x), at(y))).collect();
                let vectors = self.constants.get(c, &self.program.steps[i].constants());
                let mut vectors = vectors.iter();
                let weight = |&(x, w): &(usize, Factor)| match w {
                    Factor::Number(w) => (at(x), Weight::Number(w)),
                    Factor::Vector(_) => (at(x), Weight::Vector(vectors.next().expect("there is one for each"))),
                };
                let weighted: Vec<_> = terms.iter().map(weight).collect();
                c.sum(self.keys, &products, &weighted, *level)
            }
            Step::Add(..) => c.add(x(0), x(1)),
            Step::Sub(..) => c.sub(x(0), x(1)),
            Step::Neg(_) => Ok(c.neg(x(0))),
            Step::AddNumber(_, value) => c.add_number(x(0), *value),
            Step::AddPlain(_, p) => c.add_plain(x(0), &self.constants.get(c, &[*p])[0]),
            Step::SubPlain(_, p) => c.sub_plain(x(0), &self.constants.get(c, &[*p])[0]),
            Step::Rotate(_, k) => c.rotate(self.keys, x(0), *k),
        }
    }
}

impl Context {
    /// Computes the values `outputs` of a program. Only what they need is computed. Another thread can end the run
    /// early: when `stop` is true, no other operation starts and the result is `Error::Stopped`.
    pub fn run(
        &self,
        program: &Program,
        keys: &EvaluationKeys,
        inputs: &[&Ciphertext],
        constants: &[&Constant],
        outputs: &[usize],
        stop: &AtomicBool,
    ) -> Result<Vec<Ciphertext>, Error> {
        let levels = program.steps.iter().zip(&program.levels).filter(|(s, _)| matches!(s, Step::Input(_)));
        let inputs_fit = inputs.len() == program.inputs && inputs.iter().zip(levels).all(|(x, (_, &l))| x.level() == l);
        if !inputs_fit || !constants.iter().map(|p| p.level()).eq(program.plains.iter().copied()) {
            return Err(Error::OtherLevel);
        }
        let count = program.len();
        let (mut readers, mut constant_readers) = (vec![0; count], vec![0; constants.len()]);
        outputs.iter().for_each(|&x| readers[x] += 1);
        let (mut followers, mut missing) = (vec![Vec::new(); count], vec![0; count]);
        let mut ready = BinaryHeap::new();
        for i in (0..count).rev().filter(|&i| !matches!(program.steps[i], Step::Input(_))) {
            if readers[i] == 0 {
                continue; // nothing needs it
            }
            program.steps[i].constants().into_iter().for_each(|p| constant_readers[p] += 1);
            for x in program.steps[i].operands() {
                readers[x] += 1;
                if !matches!(program.steps[x], Step::Input(_)) {
                    followers[x].push(i);
                    missing[i] += 1;
                }
            }
            if missing[i] == 0 {
                ready.push(Reverse(i));
            }
        }
        let state = State { ready, missing, readers, values: vec![None; count], running: 0, error: None };
        let most = rayon::current_num_threads().min(MOST);
        let state = Mutex::new(state);
        let constants = Constants::new(constants, constant_readers);
        let run = Run { context: self, keys, program, inputs, constants, stop, followers, most, state };
        rayon::scope(|scope| run.start(scope, &mut run.state()));
        let state = run.state();
        match state.error {
            Some(error) => Err(error),
            None => Ok(outputs.iter().map(|&x| Ciphertext::clone(&run.held(&state, x))).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Secret, Shape};
    use super::*;

    fn bytes(x: &[Ciphertext]) -> Vec<Vec<u8>> {
        x.iter().map(Ciphertext::to_bytes).collect()
    }

    fn setup() -> (Context, EvaluationKeys, Vec<Ciphertext>) {
        let shape = Shape { n: 1 << 11, depth: 5, scale_bits: 40, base_bits: 60, special: 2, special_bits: 50 };
        let c = Context::new(shape, None).expect("possible");
        let s = Secret::random(&c);
        let keys = EvaluationKeys::new(&c, &s, &c.steps(&[1, 5]));
        let x = (0..3).map(|k| c.encrypt(&s, &vec![0.1 * f64::from(k) + 0.3; 1 << 10])).collect();
        (c, keys, x)
    }

    #[test]
    fn a_program_gives_the_same_bits_as_its_operations_one_by_one() {
        let (c, keys, x) = setup();
        let p = c.encode(&[0.5, -1.0, 2.0], 4);
        let constant = Constant::new(vec![0.5, -1.0, 2.0], 4);
        let mut program = Program::new();
        let [a, b, d] = [0, 1, 2].map(|_| program.input(5));
        let w = program.plain(4);
        // many independent products, then a chain that joins them
        let mut square =
            |k: i32| program.sum(vec![(a, a), (b, d)], vec![(d, Factor::Number(f64::from(k)))], 5).expect("levels");
        let squares: Vec<_> = (0..12).map(&mut square).collect();
        let _unused = program.rotate(squares[0], 3); // there is no key for it, and nothing needs it
        let mut out = squares[0];
        for (k, &s) in squares.iter().enumerate() {
            let turned = program.rotate(s, if k % 2 == 0 { 1 } else { 5 });
            out = if k % 3 == 0 { program.sub(out, turned) } else { program.add(out, turned) };
        }
        let negative = program.neg(out);
        let shifted = program.add_plain(negative, w).expect("same level");
        let shifted = program.add_number(shifted, 0.25);
        let last = program.sum(vec![(shifted, a)], vec![(out, Factor::Vector(w))], 4).expect("there are levels");
        assert_eq!((program.level(last), program.level(out)), (3, 4));

        let one: Vec<_> = (0..12)
            .map(|k| {
                c.sum(&keys, &[(&x[0], &x[0]), (&x[1], &x[2])], &[(&x[2], Weight::Number(f64::from(k)))], 5).unwrap()
            })
            .collect();
        let mut sum = one[0].clone();
        for (k, s) in one.iter().enumerate() {
            let turned = c.rotate(&keys, s, if k % 2 == 0 { 1 } else { 5 }).unwrap();
            sum = if k % 3 == 0 { c.sub(&sum, &turned) } else { c.add(&sum, &turned) }.unwrap();
        }
        let y = c.add_number(&c.add_plain(&c.neg(&sum), &p).unwrap(), 0.25).unwrap();
        let end = c.sum(&keys, &[(&y, &x[0])], &[(&sum, Weight::Vector(&p))], 4).unwrap();
        let expected = bytes(&[end, sum, x[1].clone()]);

        let inputs: Vec<&Ciphertext> = x.iter().collect();
        for threads in [1, 2, 7, 40] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("threads");
            let run = || c.run(&program, &keys, &inputs, &[&constant], &[last, out, b], &AtomicBool::new(false));
            assert_eq!(bytes(&pool.install(run).expect("possible")), expected, "{threads} threads");
        }
    }

    #[test]
    fn what_is_not_possible_is_refused() {
        let (c, keys, x) = setup();
        let mut program = Program::new();
        let a = program.input(5);
        let w = program.plain(2);
        assert_eq!(program.sum(vec![(a, a)], vec![], 0), Err(Error::NoLevelLeft));
        assert_eq!(program.sum(vec![(a, a)], vec![], 6), Err(Error::NoLevelLeft));
        assert_eq!(program.sum(vec![], vec![(a, Factor::Vector(w))], 5), Err(Error::OtherLevel));
        assert_eq!(program.add_plain(a, w), Err(Error::OtherLevel));
        let turned = program.rotate(a, 3);
        let after = program.neg(turned);
        let (p, go) = (Constant::new(vec![1.0], 2), AtomicBool::new(false));
        let run = |x: &[&Ciphertext], stop: &AtomicBool| c.run(&program, &keys, x, &[&p], &[after], stop).err();
        assert_eq!(run(&[&x[0]], &go), Some(Error::NoRotation(3)));
        assert_eq!(run(&[&x[0]], &AtomicBool::new(true)), Some(Error::Stopped));
        assert_eq!(run(&[], &go), Some(Error::OtherLevel));
        assert_eq!(run(&[&c.at_level(&x[0], 4).unwrap()], &go), Some(Error::OtherLevel));
    }
}
