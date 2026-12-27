package main

import (
	"encoding/binary"
	"log"
	"math"
	"math/big"
	"math/bits"
	"os"
	"strconv"
	"strings"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// kinds of objects
const (
	kindSecret     = 7
	kindCiphertext = 9
)

// vectors encrypts and decrypts vectors as the engine does for the models that are not linear.
type vectors struct {
	params ckks.Parameters
	key    *rlwe.SecretKey
	base   int       // primes of level 0
	scales []float64 // scale of each level
	order  [][]int
}

func readVectors(shape, secret string) *vectors {
	var numbers []int
	for _, field := range strings.Split(shape, ",") {
		numbers = append(numbers, must(strconv.Atoi(field)))
	}
	if len(numbers) != 6 {
		log.Fatal("the shape has six numbers")
	}
	n, depth := numbers[0], numbers[1]
	primes, scales := chain(uint64(2*n), depth, numbers[2], numbers[3], numbers[4], numbers[5])
	c := &vectors{base: len(primes) - depth, scales: scales}
	c.params = must(ckks.NewParametersFromLiteral(ckks.ParametersLiteral{
		LogN: bits.Len(uint(n)) - 1, Q: primes, LogDefaultScale: numbers[2],
	}))
	c.key = secretKey(c.params.Parameters, open(secret, kindSecret).bytes(32))
	c.order = evaluationOrder(c.params.RingQ())
	return c
}

// chain gives the primes of a ciphertext, the ones of level 0 first, and the scale of each level.
func chain(step uint64, depth, scaleBits, baseBits, special, specialBits int) ([]uint64, []float64) {
	used := map[uint64]bool{}
	free := func(q uint64) bool {
		if used[q] || !new(big.Int).SetUint64(q).ProbablyPrime(20) {
			return false
		}
		used[q] = true
		return true
	}
	below := func(size int) uint64 {
		q := uint64(1)<<size - step + 1
		for !free(q) {
			q -= step
		}
		return q
	}
	// the primes of the evaluation keys are chosen first, so the others skip them
	for range special {
		below(specialBits)
	}
	var primes []uint64
	if baseBits <= residueBits {
		primes = append(primes, below(baseBits))
	} else {
		primes = append(primes, below((baseBits+1)/2), below(baseBits/2))
	}
	base := len(primes)
	scale := math.Exp2(float64(scaleBits))
	if scaleBits == residueBits {
		scale *= 63.0 / 64.0
	}
	primes, scales := append(primes, make([]uint64, depth)...), make([]float64, depth+1)
	scales[depth] = scale
	for level := depth; level > 0; level-- {
		q := nearest(uint64(math.Round((scale-1)/float64(step))), step, free)
		scale = scale * scale / float64(q)
		primes[base+level-1], scales[level-1] = q, scale
	}
	return primes, scales
}

// nearest looks for a free prime around center*step + 1, one step further each time, above first.
func nearest(center, step uint64, free func(uint64) bool) uint64 {
	for k := uint64(0); ; k++ {
		if q := (center+k)*step + 1; q>>residueBits == 0 && free(q) {
			return q
		}
		if k < center {
			if q := (center-k-1)*step + 1; q > step && free(q) {
				return q
			}
		}
	}
}

// rows reads the first rows of a transformed polynomial.
func (c *vectors) rows(r *reader, out ring.Poly) {
	size := c.params.N() * residueBits / 8
	for p := range out.Coeffs {
		raw := r.bytes(size)
		for i, at := range c.order[p] {
			var v uint64
			for j := range residueBits {
				bit := i*residueBits + j
				v |= uint64(raw[bit/8]>>(bit%8)&1) << j
			}
			out.Coeffs[p][at] = v
		}
	}
}

func (c *vectors) writeRows(out []byte, x ring.Poly) []byte {
	for p := range x.Coeffs {
		raw := make([]byte, c.params.N()*residueBits/8)
		for i, at := range c.order[p] {
			for j := range residueBits {
				bit := i*residueBits + j
				raw[bit/8] |= byte(x.Coeffs[p][at]>>j&1) << (bit % 8)
			}
		}
		out = append(out, raw...)
	}
	return out
}

func (c *vectors) slots(path string) []float64 {
	r := open(path, kindCiphertext)
	level, seeded := r.number(), r.number() == 1
	ct := ckks.NewCiphertext(c.params, 1, c.base+level-1)
	ct.Scale = rlwe.NewScale(c.scales[level])
	c.rows(r, ct.Value[0])
	if seeded {
		seed := r.bytes(32)
		for p, q := range c.params.Q()[:c.base+level] {
			uniform(stream(seed, uint64(p)), q, ct.Value[1].Coeffs[p], c.order[p])
		}
	} else {
		c.rows(r, ct.Value[1])
	}
	if len(r.data) > 0 {
		log.Fatal("the ciphertext is longer than its level")
	}
	out := make([]float64, c.params.MaxSlots())
	plain := rlwe.NewDecryptor(c.params, c.key).DecryptNew(ct)
	if err := ckks.NewEncoder(c.params).Decode(plain, out); err != nil {
		log.Fatal(err)
	}
	return out
}

func (c *vectors) encrypt(path string, values []float64) {
	level := len(c.scales) - 1
	plain := ckks.NewPlaintext(c.params, c.params.MaxLevel())
	plain.Scale = rlwe.NewScale(c.scales[level])
	if err := ckks.NewEncoder(c.params).Encode(values, plain); err != nil {
		log.Fatal(err)
	}
	ct := must(rlwe.NewEncryptor(c.params, c.key).EncryptNew(plain))
	out := append([]byte("cken"), 1, kindCiphertext)
	out = binary.LittleEndian.AppendUint64(out, uint64(level))
	out = binary.LittleEndian.AppendUint64(out, 0) // both polynomials follow, no seed
	out = c.writeRows(c.writeRows(out, ct.Value[0]), ct.Value[1])
	if err := os.WriteFile(path, out, 0o600); err != nil {
		log.Fatal(err)
	}
}
