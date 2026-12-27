# Design

This document describes what the engine is meant to be. The last section lists what is implemented; everything else is
a plan, and the design may change as measurements come in.

## Purpose

`ckksml-engine` evaluates trained machine learning models on encrypted samples with the CKKS scheme (Cheon, Kim, Kim
and Song, ASIACRYPT 2017). It is a backend of [ckksml](https://github.com/enkando/ckksml), next to OpenFHE,
SEAL and Lattigo.

Those libraries receive one operation at a time. The engine is made for programs that are known before they run, so it
can choose parameters, keys and the order of operations before anything is encrypted.

## Two levels

A linear model that returns scores is one instruction: the engine plans it, encrypts for it and evaluates it as a whole
(see "Linear models").

Every other model is a program of ckksml on ciphertexts with slots. Its operations are not those of a general library:

| Operation | Cost |
|---|---|
| sum of products of ciphertexts and of ciphertexts with public weights | one relinearization and one division, whatever its length |
| weighted sum | one division; the terms may come from any higher level |
| rotation | one key switch |

The backend in ckksml does not compute anything when the model asks for it. It collects the terms of each sum, records
the operations in a program, and gives the engine the whole program when the results are needed. The engine then knows
everything that the model does:

- Operations that do not depend on one another run at the same time, at most 32 of them. A single operation has little
  work to share between cores, above all at the low levels.
- A ciphertext is freed as soon as its last use ends.
- A public vector of the model is kept as its values, and encoded by the operation that needs it. Its encoding takes one
  number for each coefficient and prime, so those of a large model together would take more memory than everything else.
  Operations that need the same vector share the encoding, and the first gigabyte stays for the next requests.
- Only what the results need is computed.
- The results have the same bits as one operation after the other, whatever the number of threads.
- The user can interrupt a run.

## Scheme

- Ring `Z[X] / (X^n + 1)`, with `n` from 2^11 to 2^13 for linear models and from 2^12 to 2^17 for the others.
- Residue number system with primes of at most 50 bits, which suits the vector units of x86-64 and ARM processors.
- Uniform ternary secret and discrete Gaussian errors with standard deviation 3.19.
- The size of the modulus for each `n` is bounded for at least 128 bits of classical security, by the estimated cost of
  the known attacks. Parameters above the bound are refused. The bounds are a few bits below the tables of the
  Homomorphic Encryption Security Standard (2018), which were computed with the attacks of that year.
- Fresh ciphertexts are encrypted with the secret key. Their random part comes from one 32-byte seed for each request.
- Each model asks only for the evaluation keys it uses. A linear model that returns scores needs none.
- The key of a rotation has only the primes of the highest level where the model rotates by that number of slots. It is
  the key for every level without the rows that nothing would read, so it reveals nothing more. Most models rotate near
  the end, where few primes are left.

## Levels and key switching

- Every ciphertext of a level has exactly the scale of that level. The scale below is `scale^2 / q`, with `q` the prime
  of the level, and each prime is the one nearest to the scale. So additions need no correction, and the difference of
  scale of a term from a higher level goes into its weight.
- Key switching is hybrid: the primes are split into digits, and the evaluation keys have extra special primes, whose
  product is at least that of each digit. The plan tries every ring and number of special primes, with special primes as
  large as the security level allows, and keeps the one with the lowest estimated cost.
- The division by the special primes and the one by the prime of the level are done at once, with one rounding.
- Changes of basis take the representative nearest to zero, with a floating-point estimate of the quotient (Halevi,
  Polyakov and Shoup, CT-RSA 2019).

## Vectors

Residues are integers of at most 50 bits, so a double holds them exactly, and a fused multiply-add gives both halves of
a product. The transforms, key switching, sums and encryption are written once over a vector of eight doubles, and
compiled for AVX-512, AVX2 and NEON. A processor with none of them uses integers. The results have the same bits in
every case. The environment variable `CKKSML_ENGINE_INSTRUCTIONS` limits the choice, to `none` or to `avx2`, which shows
what the vectors contribute.

Work is ordered by rows of the result: each row is converted, transformed, multiplied and divided without leaving the
cache of one core.

## Linear models

A weighted sum only needs additions and products by constants, which act on the coefficients of a polynomial as they do
on encoded slots. Linear models therefore skip the CKKS slot encoding: each coefficient holds one value, which doubles
the values in a polynomial and avoids the error that the encoding amplifies. It also removes the rescaling and every
evaluation key.

- Inputs are clipped to the range of each feature and mapped to `[-1, 1]`, so the precision does not depend on units.
- The plan chooses the smallest ring, and the split of the modulus between inputs and weights, for which the error of
  every score stays below the requested precision. The bound covers rounding and eight standard deviations of the
  encryption error.
- Most of the work of the server is a matrix product modulo word-sized primes.
- The response holds only the coefficients with results.

The module documentation of `linear` describes the two layouts.

## Stored and sent data

Objects start with a format version and are read without trusting any length. A secret key is stored as the 32-byte seed
it comes from. Residues take 50 bits each, so the request for one sample with 30 features and two primes has 447 bytes.
Each plan has a random identifier, and data of another plan is refused. The program that reads parameters states the
security level that they must reach, and parameters below it are refused.

Every implementation must agree on these choices:

- The primes are 1 modulo `2n`. Those of linear models are the largest ones of 50 bits.
- Transformed polynomials hold the evaluations at `psi^(2 bitrev(i) + 1)`, where `psi` is the first
  `g^((q - 1) / 2n)` of order `2n` for `g = 2, 3, ...`.
- Random values come from ChaCha20 with a 64-bit counter and a 64-bit stream number, read as little-endian 64-bit words.
  A uniform residue is the low bits of a word, as many as the prime has, skipped when it is not below the prime. The
  coefficients of the secret key are `floor(3 w / 2^64) - 1` for the words `w` of stream 0 of its seed.
- The polynomial of feature `f` in group `g` modulo prime number `p` comes from stream
  `(g * features + f) * primes + p` of the seed of the request.
- The primes of the other models are chosen in this order, each one different from those before: the special primes, the
  largest of their size; the prime of level 0, or two that share its bits, the larger half first; and the primes from
  the last level to the first, each the nearest to the scale of its level, the one above first when `(scale - 1) / 2n`
  rounded is as near. The scale of the last level is the requested one, or `63/64` of it when it has 50 bits.
- An encrypted vector holds its level, whether its random polynomial is given by a seed, and its polynomials,
  transformed. The random polynomial modulo prime number `p` comes from stream `p` of that seed. Slot `j` is the value
  of the message at `exp(i pi 5^j / n)`.

## Many short vectors in one ciphertext

Trees and support vector machines take vectors that repeat a few values, one for each sample, in all the slots. Such a
vector is a polynomial in a power of `X`, and its other coefficients are free:

- With `s` slots, `m` vectors of `p` values, `m` a power of two and `m p <= s`, vector `j` is in the coefficients of
  `X^(r(j) s / (m p) + i s / p)`, at `1 / m` of the scale of the top level, where `r(j)` has the `log2 m` bits of `j` in
  reverse order.
- The server separates them in `log2 m` stages, as in SealPIR (Angel, Chen, Laine and Setty, IEEE S&P 2018). Stage `k`
  rotates by `p m / 2^(k + 1)` slots. The sum with the rotation has the even vectors, and the difference, times a power of
  `X`, the odd ones. Each stage doubles the message, so the vectors end at the scale of the level. No level is used.
- `m` vectors take at most `m - 1` rotations, and the keys of `log2 m` of them. With the bits reversed, the first stage
  separates the first half of the vectors from the second one, so the server skips every stage whose vectors the model
  does not read.

The server learns the number of vectors and their length, as it does when each one has a ciphertext.

## Keys shared by several parties

The secret key is the sum of one ternary secret for each party. The protocol is the one of Mouchet, Troncoso-Pastoriza,
Bossuat and Hubaux (PETS 2021):

- In the first round each party sends its shares of the public key and of the rotation keys, encryptions of its secret
  under a temporary one, encryptions of zero, and a public key of its own. The server adds them.
- In the second round each party sends its share of the relinearization key. It is the sum of the two shares of the
  paper, so the server learns less than there.
- The polynomials that the parties have in common come from a public seed of the session, with one derived seed for each
  key. Every session draws new secrets.
- To give a result to one party, every party sends a share that moves the ciphertext to the key of that party. The errors
  of a share have standard deviation 2^30 unless the program chooses another one. They are sums of multiples of the usual
  errors, which gives a discrete Gaussian in a time that does not depend on the values.

The parties and the server must follow the protocol, and the server must not collude with a party.

## Threat model

- The server follows the protocol but may study everything it receives. It never holds the secret key.
- Decrypted CKKS results carry an error that depends on the secret key (Li and Micciancio, EUROCRYPT 2021). Results that
  leave the client need additional noise before they are shared.
- The engine protects the samples of the client, not the model. The client generates the random part of its request, so
  the response to one request is enough to compute the weights of a linear model, and the errors in the results of the
  other models depend on their weights. A server that must keep its model secret needs another protocol.
- Arithmetic on secret values has no branches or memory accesses that depend on them. `crates/core/examples/timing.rs`
  compares the time of the client's operations on a fixed secret and on random ones.
- The engine erases the memory in which it held a secret, a message or an error. It cannot erase the objects of Python
  that hold samples, results and stored keys.

In a web page, the client is the same code compiled to WebAssembly, with the random numbers of the browser. Two more
things have to be trusted there. The page itself comes from a server, and a server that changes it can read the samples
before they are encrypted. And the browser compiles the code again, so nothing guarantees that operations on secret
values take a constant time, or that the memory of a key is erased.

## Correctness

- Every transform and sampler is compared with a direct, slow computation.
- Two more clients, written from the byte format with Lattigo and with OpenFHE (`interop`), decrypt what the engine
  encrypts and computes, and the engine computes on what they encrypt. The one with Lattigo covers linear models and the
  operations of the others, and the one with OpenFHE the latter.
- The lattice estimator gives the cost of the known attacks on the largest modulus of every ring, in each change of the
  limits and once a month with its newest version (`ci/security.py`).
- Each model must give the same predictions as its simulation in ckksml.
- Vector implementations must give the same bits as the portable one.
- Every object that is read from bytes is damaged at random, in each change and for hours every week. Reading must refuse
  it or give an object with exactly those bytes, and computing with that object must not stop the program.

## Alternatives that were measured

Each of these would add a part to the engine. The figures come from the models of `benchmarks/models.py`.

- **Instructions for distances and activations.** Whole sums already have one relinearization and one rescaling: the 92
  products of a support vector machine take 18 key switches. A separate instruction would run the same steps.
- **Several levels in one prime** (Grafting, ePrint 2024/1014). Primes have at most 50 bits, so two levels share one
  only with a scale of 25 bits. The error of a forest then goes from about 2e-6 to 1e-3. With three levels in two
  primes, whose error is acceptable, the estimated gain is at most 1.2 times, and some models need a larger ring and
  become slower.
- **Matrix products with BLAS** (ePrint 2026/3066). The loops that they would replace take 15 to 17 % of the time of a
  neural network, and the rest would not change.

## Status

Experimental, with no external review.

| Part | State |
|---|---|
| Arithmetic modulo word-sized primes, with vectors | implemented |
| Negacyclic number-theoretic transform | implemented |
| Sampling, secret keys, modulus limits | implemented |
| Linear models: planning, encryption, evaluation, decryption | implemented |
| Products, weighted sums, rotations and their evaluation keys | implemented |
| Serialization of keys, models, ciphertexts, requests and responses | implemented |
| Programs recorded first and run as a whole | implemented |
| Python package | implemented |
| Use from ckksml, for every model without bootstrapping | implemented |
| Exchange of ciphertexts with Lattigo | implemented |
| Client for web browsers | implemented |
| Bootstrapping | not included |
| Keys shared by several data owners | implemented |
