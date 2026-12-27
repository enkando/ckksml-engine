// Command lattigo is a second client of ckksml-engine, written from the byte format and computed with Lattigo. The
// tests use it to check that ciphertexts mean the same to an independent implementation.
//
// Linear models:
//
//	lattigo inputs CLIENT REQUEST     decrypts a request and prints the samples
//	lattigo encrypt CLIENT REQUEST    encrypts the samples of the standard input into a request
//	lattigo scores CLIENT RESPONSE    decrypts a response and prints the scores
//
// The other models, whose ciphertexts are encrypted vectors. SHAPE is the six numbers of the parameters, with commas:
//
//	lattigo slots SHAPE SECRET CIPHERTEXT     decrypts a ciphertext and prints its slots
//	lattigo vector SHAPE SECRET CIPHERTEXT    encrypts the vector of the standard input
package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"math/big"
	"math/bits"
	"os"
	"strconv"
	"strings"

	crand "crypto/rand"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/utils/sampling"
	"golang.org/x/crypto/chacha20"
)

const residueBits = 50

// kinds of objects
const (
	kindClient   = 2
	kindRequest  = 4
	kindResponse = 5
)

// reader reads the fields of an object.
type reader struct{ data []byte }

func open(path string, kind byte) *reader {
	data := must(os.ReadFile(path))
	if len(data) < 6 || string(data[:4]) != "cken" || data[4] != 1 || data[5] != kind {
		log.Fatalf("%s is not an object of kind %d", path, kind)
	}
	return &reader{data[6:]}
}

func (r *reader) bytes(n int) []byte {
	out := r.data[:n]
	r.data = r.data[n:]
	return out
}

func (r *reader) number() int { return int(binary.LittleEndian.Uint64(r.bytes(8))) }

func (r *reader) floats(n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(r.bytes(8)))
	}
	return out
}

// residues reads, for each prime, a list of residues.
func (r *reader) residues() [][]uint64 {
	primes, count := int(r.bytes(1)[0]), r.number()
	out := make([][]uint64, primes)
	for p := range out {
		raw := r.bytes((count*residueBits + 7) / 8)
		out[p] = make([]uint64, count)
		for i := range out[p] {
			for j := range residueBits {
				bit := i*residueBits + j
				out[p][i] |= uint64(raw[bit/8]>>(bit%8)&1) << j
			}
		}
	}
	return out
}

func writeResidues(out []byte, x [][]uint64) []byte {
	out = append(out, byte(len(x)))
	out = binary.LittleEndian.AppendUint64(out, uint64(len(x[0])))
	for _, x := range x {
		raw := make([]byte, (len(x)*residueBits+7)/8)
		for i, v := range x {
			for j := range residueBits {
				bit := i*residueBits + j
				raw[bit/8] |= byte(v>>j&1) << (bit % 8)
			}
		}
		out = append(out, raw...)
	}
	return out
}

// client is the content of a stored client, with the key as Lattigo holds it.
type client struct {
	id                      []byte
	n, features, outputs    int
	inputScale, weightScale float64
	lower, upper            []float64
	params                  rlwe.Parameters
	ring                    *ring.Ring
	key                     *rlwe.SecretKey
	order                   [][]int // for each prime, the position in Lattigo of each evaluation of the engine
}

func readClient(path string) *client {
	r := open(path, kindClient)
	seed := r.bytes(32)
	c := &client{id: r.bytes(16)}
	r.bytes(1) // security level
	primes := int(r.bytes(1)[0])
	c.n, c.features, c.outputs = r.number(), r.number(), r.number()
	scales := r.floats(2)
	c.inputScale, c.weightScale = scales[0], scales[1]
	c.lower, c.upper = r.floats(c.features), r.floats(c.features)

	moduli := largestPrimes(primes, uint64(2*c.n))
	c.params = must(rlwe.NewParametersFromLiteral(rlwe.ParametersLiteral{
		LogN: bits.Len(uint(c.n)) - 1, Q: moduli, NTTFlag: true,
	}))
	c.ring = c.params.RingQ()

	c.key = secretKey(c.params, seed)
	c.order = evaluationOrder(c.ring)
	return c
}

// secretKey expands the seed of a key.
func secretKey(params rlwe.Parameters, seed []byte) *rlwe.SecretKey {
	key, r := rlwe.NewSecretKey(params), params.RingQ()
	random := stream(seed, 0)
	for i := range params.N() {
		high, _ := bits.Mul64(random(), 3)
		for p, q := range r.ModuliChain() {
			key.Value.Q.Coeffs[p][i] = (high + q - 1) % q
		}
	}
	r.NTT(key.Value.Q, key.Value.Q)
	r.MForm(key.Value.Q, key.Value.Q)
	return key
}

// largestPrimes gives the largest primes of 50 bits that are 1 modulo step.
func largestPrimes(count int, step uint64) []uint64 {
	var out []uint64
	for q := uint64(1)<<residueBits - step + 1; len(out) < count; q -= step {
		if new(big.Int).SetUint64(q).ProbablyPrime(20) {
			out = append(out, q)
		}
	}
	return out
}

// evaluationOrder matches the evaluation points of both transforms. The engine evaluates at psi^(2 bitrev(i) + 1), with
// psi the first element g^((q-1)/2n) of order 2n for g = 2, 3, ...; Lattigo shows its points by transforming X.
func evaluationOrder(r *ring.Ring) [][]int {
	x, n, moduli := r.NewPoly(), r.N(), r.ModuliChain()
	for p := range moduli {
		x.Coeffs[p][1] = 1
	}
	r.NTT(x, x)
	out := make([][]int, len(moduli))
	for p, q := range moduli {
		position := make(map[uint64]int, n)
		for i, point := range x.Coeffs[p] {
			position[point%q] = i
		}
		modulus := new(big.Int).SetUint64(q)
		pow := func(x, e uint64) uint64 {
			return new(big.Int).Exp(new(big.Int).SetUint64(x), new(big.Int).SetUint64(e), modulus).Uint64()
		}
		var psi uint64
		for g := uint64(2); ; g++ {
			if psi = pow(g, (q-1)/uint64(2*n)); pow(psi, uint64(n)) == q-1 {
				break
			}
		}
		logN := bits.Len(uint(n)) - 1
		out[p] = make([]int, n)
		for i := range out[p] {
			reversed := bits.Reverse64(uint64(i)) >> (64 - logN)
			found, ok := position[pow(psi, 2*reversed+1)]
			if !ok {
				log.Fatal("the transforms do not evaluate at the same points")
			}
			out[p][i] = found
		}
	}
	return out
}

// stream gives the 64-bit words of ChaCha20 for a seed and a 64-bit stream number, with a 64-bit counter.
func stream(seed []byte, number uint64) func() uint64 {
	nonce := make([]byte, chacha20.NonceSize)
	binary.LittleEndian.PutUint64(nonce[4:], number)
	cipher := must(chacha20.NewUnauthenticatedCipher(seed, nonce))
	return func() uint64 {
		word := make([]byte, 8)
		cipher.XORKeyStream(word, word)
		return binary.LittleEndian.Uint64(word)
	}
}

// mask gives the random polynomial of a feature in a group of samples, in the order of Lattigo.
func (c *client) mask(seed []byte, group, feature int) ring.Poly {
	out := c.ring.NewPoly()
	primes := len(c.order)
	for p, q := range c.ring.ModuliChain() {
		uniform(stream(seed, uint64((group*c.features+feature)*primes+p)), q, out.Coeffs[p], c.order[p])
	}
	return out
}

// uniform fills a transformed polynomial modulo q, in the order of Lattigo.
func uniform(random func() uint64, q uint64, out []uint64, order []int) {
	mask := uint64(1)<<bits.Len64(q) - 1
	for i := 0; i < len(out); {
		if v := random() & mask; v < q {
			out[order[i]] = v
			i++
		}
	}
}

// polynomial is one ciphertext: which value each of its coefficients holds.
type polynomial struct {
	group, feature int
	values         []int // position in the list of values
	coefficients   []int
}

// samples lists the polynomials of a request.
func (c *client) samples(count int) []polynomial {
	if count*c.features <= c.n {
		x := polynomial{}
		for i := range count * c.features {
			x.values, x.coefficients = append(x.values, i), append(x.coefficients, i)
		}
		return []polynomial{x}
	}
	var out []polynomial
	for first := 0; first < count; first += c.n {
		for f := range c.features {
			x := polynomial{group: first / c.n, feature: f}
			for s := first; s < min(count, first+c.n); s++ {
				x.values, x.coefficients = append(x.values, s*c.features+f), append(x.coefficients, s-first)
			}
			out = append(out, x)
		}
	}
	return out
}

// scores lists the polynomials of a response.
func (c *client) scores(count int) []polynomial {
	size, step := c.n, 1
	if count*c.features <= c.n {
		size, step = count, c.features
	}
	var out []polynomial
	for k := range c.outputs {
		for first := 0; first < count; first += size {
			x := polynomial{}
			for s := first; s < min(count, first+size); s++ {
				x.values, x.coefficients = append(x.values, s*c.outputs+k), append(x.coefficients, (s-first)*step)
			}
			out = append(out, x)
		}
	}
	return out
}

// decrypt adds the values of one ciphertext to out.
func (c *client) decrypt(x polynomial, values [][]uint64, mask ring.Poly, out []float64) {
	ct := rlwe.NewCiphertext(c.params, 1, c.params.MaxLevel())
	ct.IsNTT = true
	for p := range values {
		for i, v := range x.values {
			ct.Value[0].Coeffs[p][x.coefficients[i]] = values[p][v]
		}
	}
	c.ring.NTT(ct.Value[0], ct.Value[0])
	ct.Value[1].CopyLvl(c.params.MaxLevel(), mask)
	pt := rlwe.NewDecryptor(c.params, c.key).DecryptNew(ct)
	if pt.IsNTT {
		c.ring.INTT(pt.Value, pt.Value)
	}
	centered := make([]*big.Int, c.n)
	for i := range centered {
		centered[i] = new(big.Int)
	}
	c.ring.PolyToBigintCentered(pt.Value, 1, centered)
	for i, v := range x.values {
		out[v], _ = new(big.Float).SetInt(centered[x.coefficients[i]]).Float64()
	}
}

func (c *client) checkID(id []byte) {
	if string(id) != string(c.id) {
		log.Fatal("the data belongs to another model")
	}
}

// rangeOf gives the middle and half the width of the range of the feature of a value.
func (c *client) rangeOf(value int) (middle, half float64) {
	f := value % c.features
	return (c.lower[f] + c.upper[f]) / 2, (c.upper[f] - c.lower[f]) / 2
}

func (c *client) inputs(path string) {
	r := open(path, kindRequest)
	c.checkID(r.bytes(16))
	seed, count := r.bytes(32), r.number()
	values := r.residues()
	out := make([]float64, count*c.features)
	for _, x := range c.samples(count) {
		c.decrypt(x, values, c.mask(seed, x.group, x.feature), out)
	}
	for i := range out {
		middle, half := c.rangeOf(i)
		out[i] = middle + half*out[i]/c.inputScale
	}
	show(out, c.features)
}

func (c *client) readScores(path string) {
	r := open(path, kindResponse)
	c.checkID(r.bytes(16))
	count := r.number()
	masks, values := r.residues(), r.residues()
	out := make([]float64, count*c.outputs)
	for i, x := range c.scores(count) {
		mask := c.ring.NewPoly()
		for p := range masks {
			for j, v := range masks[p][i*c.n : (i+1)*c.n] {
				mask.Coeffs[p][c.order[p][j]] = v
			}
		}
		c.decrypt(x, values, mask, out)
	}
	for i := range out {
		out[i] /= c.inputScale * c.weightScale
	}
	show(out, c.outputs)
}

func (c *client) encrypt(path string) {
	samples := readSamples(os.Stdin)
	count := len(samples) / c.features
	seed := make([]byte, 32)
	must(crand.Read(seed))
	errorSampler := must(ring.NewSampler(must(sampling.NewPRNG()), c.ring, c.params.Xe(), false))
	values := make([][]uint64, len(c.order))
	for p := range values {
		values[p] = make([]uint64, len(samples))
	}
	for _, x := range c.samples(count) {
		plain := errorSampler.ReadNew()
		product := c.mask(seed, x.group, x.feature)
		c.ring.MulCoeffsMontgomery(product, c.key.Value.Q, product)
		c.ring.INTT(product, product)
		c.ring.Sub(plain, product, plain)
		for i, v := range x.values {
			middle, half := c.rangeOf(v)
			scaled := new(big.Int)
			if half > 0 {
				scaled.SetInt64(int64(math.Round((samples[v] - middle) / half * c.inputScale)))
			}
			for p, q := range c.ring.ModuliChain() {
				residue := new(big.Int).Mod(scaled, new(big.Int).SetUint64(q)).Uint64()
				values[p][v] = (plain.Coeffs[p][x.coefficients[i]] + residue) % q
			}
		}
	}
	out := append([]byte("cken"), 1, kindRequest)
	out = append(append(out, c.id...), seed...)
	out = binary.LittleEndian.AppendUint64(out, uint64(count))
	if err := os.WriteFile(path, writeResidues(out, values), 0o600); err != nil {
		log.Fatal(err)
	}
}

func readSamples(in io.Reader) []float64 {
	var out []float64
	reader := bufio.NewReader(in)
	for {
		line, err := reader.ReadString('\n')
		for _, field := range strings.Fields(line) {
			out = append(out, must(strconv.ParseFloat(field, 64)))
		}
		if errors.Is(err, io.EOF) {
			return out
		}
		if err != nil {
			log.Fatal(err)
		}
	}
}

func show(values []float64, columns int) {
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()
	for i, v := range values {
		end := " "
		if (i+1)%columns == 0 {
			end = "\n"
		}
		fmt.Fprint(out, strconv.FormatFloat(v, 'g', -1, 64), end)
	}
}

func must[T any](x T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return x
}

func main() {
	log.SetFlags(0)
	if len(os.Args) == 5 {
		c := readVectors(os.Args[2], os.Args[3])
		switch os.Args[1] {
		case "slots":
			show(c.slots(os.Args[4]), 1)
		case "vector":
			c.encrypt(os.Args[4], readSamples(os.Stdin))
		default:
			log.Fatalf("unknown command %q", os.Args[1])
		}
		return
	}
	if len(os.Args) != 4 {
		log.Fatal("usage: lattigo inputs|encrypt|scores CLIENT FILE, or lattigo slots|vector SHAPE SECRET FILE")
	}
	c := readClient(os.Args[2])
	switch os.Args[1] {
	case "inputs":
		c.inputs(os.Args[3])
	case "encrypt":
		c.encrypt(os.Args[3])
	case "scores":
		c.readScores(os.Args[3])
	default:
		log.Fatalf("unknown command %q", os.Args[1])
	}
}
