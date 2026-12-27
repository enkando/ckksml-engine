// A client of the encrypted vectors of ckksml-engine, written from the byte format and computed with OpenFHE. The tests
// use it to check that ciphertexts mean the same to an independent implementation.
//
//     openfhe slots SHAPE SECRET CIPHERTEXT     decrypts a ciphertext and prints its slots
//     openfhe vector SHAPE SECRET CIPHERTEXT    encrypts the vector of the standard input
//
// SHAPE is the six numbers of the parameters, with commas. The program only runs on machines that are little-endian.

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "math/dftransform.h"
#include "openfhe.h"

using namespace lbcrypto;

namespace {

constexpr int RESIDUE_BITS = 50;
constexpr uint8_t SECRET = 7, CIPHERTEXT = 9;
using Bytes = std::vector<uint8_t>;

[[noreturn]] void fail(const std::string& why) {
    throw std::runtime_error(why);
}

/// Reads the fields of an object.
class Reader {
public:
    Reader(const std::string& path, uint8_t kind) {
        std::ifstream file(path, std::ios::binary);
        data.assign(std::istreambuf_iterator<char>(file), {});
        if (data.size() < 6 || std::memcmp(data.data(), "cken", 4) != 0 || data[4] != 1 || data[5] != kind)
            fail(path + " is not an object of the expected kind");
        at = 6;
    }

    const uint8_t* bytes(size_t count) {
        if (count > data.size() - at)
            fail("the object is too short");
        at += count;
        return data.data() + at - count;
    }

    uint64_t number() {
        uint64_t x;
        std::memcpy(&x, bytes(8), 8);
        return x;
    }

    bool finished() const {
        return at == data.size();
    }

private:
    Bytes data;
    size_t at;
};

/// The 64-bit words of ChaCha20 with a 64-bit counter and a 64-bit stream number.
class Stream {
public:
    Stream(const uint8_t* seed, uint64_t number) {
        const std::array<uint32_t, 4> constants{0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
        std::copy(constants.begin(), constants.end(), state.begin());
        std::memcpy(&state[4], seed, 32);
        state[12] = state[13] = 0;
        std::memcpy(&state[14], &number, 8);
    }

    uint64_t next() {
        if (used == 16)
            refill();
        uint64_t word;
        std::memcpy(&word, &block[used], 8);
        used += 2;
        return word;
    }

private:
    void refill() {
        block = state;
        auto turn = [](uint32_t x, int by) { return x << by | x >> (32 - by); };
        auto quarter = [&](int a, int b, int c, int d) {
            auto& x = block;
            x[a] += x[b], x[d] = turn(x[d] ^ x[a], 16);
            x[c] += x[d], x[b] = turn(x[b] ^ x[c], 12);
            x[a] += x[b], x[d] = turn(x[d] ^ x[a], 8);
            x[c] += x[d], x[b] = turn(x[b] ^ x[c], 7);
        };
        for (int round = 0; round < 10; ++round) {
            for (int i = 0; i < 4; ++i)
                quarter(i, 4 + i, 8 + i, 12 + i);
            for (int i = 0; i < 4; ++i)
                quarter(i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4);
        }
        for (int i = 0; i < 16; ++i)
            block[i] += state[i];
        if (++state[12] == 0)
            ++state[13];
        used = 0;
    }

    std::array<uint32_t, 16> state{}, block{};
    int used = 16;
};

/// The primes of a ciphertext, the ones of level 0 first, and the scale of each level.
struct Chain {
    std::vector<uint64_t> primes;
    std::vector<double> scales;
    size_t base = 0;

    Chain(uint64_t step, int depth, int scaleBits, int baseBits, int special, int specialBits) {
        // the primes of the evaluation keys are chosen first, so the others skip them
        for (int i = 0; i < special; ++i)
            below(specialBits, step);
        if (baseBits <= RESIDUE_BITS) {
            primes = {below(baseBits, step)};
        }
        else {
            const uint64_t larger = below((baseBits + 1) / 2, step);
            primes                = {larger, below(baseBits / 2, step)};
        }
        base         = primes.size();
        double scale = std::exp2(scaleBits) * (scaleBits == RESIDUE_BITS ? 63.0 / 64.0 : 1.0);
        primes.resize(base + depth);
        scales.resize(depth + 1);
        scales[depth] = scale;
        for (int level = depth; level > 0; --level) {
            const uint64_t q         = nearest(static_cast<uint64_t>(std::round((scale - 1) / step)), step);
            scale                    = scale * scale / static_cast<double>(q);
            primes[base + level - 1] = q;
            scales[level - 1]        = scale;
        }
    }

private:
    bool take(uint64_t q) {
        return !used.count(q) && MillerRabinPrimalityTest(NativeInteger(q)) && used.insert(q).second;
    }

    uint64_t below(int bits, uint64_t step) {
        uint64_t q = (uint64_t(1) << bits) - step + 1;
        while (!take(q))
            q -= step;
        return q;
    }

    /// Looks around center * step + 1, one step further each time, above first.
    uint64_t nearest(uint64_t center, uint64_t step) {
        for (uint64_t k = 0;; ++k) {
            const uint64_t above = (center + k) * step + 1;
            if (above >> RESIDUE_BITS == 0 && take(above))
                return above;
            if (k < center && center - k - 1 > 0 && take((center - k - 1) * step + 1))
                return (center - k - 1) * step + 1;
        }
    }

    std::set<uint64_t> used;
};

using Parameters = std::shared_ptr<ILDCRTParams<BigInteger>>;

class Vectors {
public:
    Vectors(const std::string& shape, const std::string& secretPath) : chain(read(shape)) {
        Reader file(secretPath, SECRET);
        const uint8_t* seed = file.bytes(32);
        Stream random(seed, 0);
        for (size_t i = 0; i < n; ++i)
            secret.push_back(static_cast<int64_t>((static_cast<unsigned __int128>(random.next()) * 3) >> 64) - 1);
    }

    std::vector<double> slots(const std::string& path) const {
        Reader file(path, CIPHERTEXT);
        const uint64_t level = file.number(), seeded = file.number();
        if (level >= chain.scales.size() || seeded > 1)
            fail("the ciphertext has another level");
        const Parameters params = parameters(chain.base + level);
        DCRTPoly c0             = rows(file, params);
        DCRTPoly c1             = seeded ? uniform(file.bytes(32), params) : rows(file, params);
        if (!file.finished())
            fail("the ciphertext is longer than its level");

        DCRTPoly message = c0 + c1 * polynomial(secret, params);
        message.SetFormat(Format::COEFFICIENT);
        const auto whole      = message.CRTInterpolate();
        const BigInteger& q   = params->GetModulus();
        const BigInteger half = q >> 1;
        auto coefficient      = [&](size_t i) {
            const BigInteger& x = whole[i];
            return (x > half ? -(q - x).ConvertToDouble() : x.ConvertToDouble()) / chain.scales[level];
        };
        std::vector<std::complex<double>> values(n / 2);
        for (size_t i = 0; i < n / 2; ++i)
            values[i] = {coefficient(i), coefficient(i + n / 2)};
        DiscreteFourierTransform::Initialize(2 * n, n / 2);
        DiscreteFourierTransform::FFTSpecial(values, 2 * n);
        std::vector<double> out;
        for (const auto& x : values)
            out.push_back(x.real());
        return out;
    }

    void encrypt(const std::string& path, const std::vector<double>& input) const {
        const size_t level = chain.scales.size() - 1;
        std::vector<std::complex<double>> values(n / 2);
        if (input.size() > values.size())
            fail("the vector has more values than there are slots");
        std::copy(input.begin(), input.end(), values.begin());
        DiscreteFourierTransform::Initialize(2 * n, n / 2);
        DiscreteFourierTransform::FFTSpecialInv(values, 2 * n);
        std::vector<int64_t> message(n);
        for (size_t i = 0; i < n / 2; ++i) {
            message[i]         = std::llround(values[i].real() * chain.scales[level]);
            message[i + n / 2] = std::llround(values[i].imag() * chain.scales[level]);
        }
        const Parameters params = parameters(chain.primes.size());
        DCRTPoly::DugType uniformGenerator;
        DCRTPoly::DggType errorGenerator(3.19);
        const DCRTPoly c1(uniformGenerator, params, Format::EVALUATION);
        const DCRTPoly error(errorGenerator, params, Format::EVALUATION);
        const DCRTPoly c0 = polynomial(message, params) + error - c1 * polynomial(secret, params);

        Bytes out{'c', 'k', 'e', 'n', 1, CIPHERTEXT};
        for (const uint64_t x : {uint64_t(level), uint64_t(0)}) {  // both polynomials follow, no seed
            const auto* raw = reinterpret_cast<const uint8_t*>(&x);
            out.insert(out.end(), raw, raw + 8);
        }
        write(out, c0);
        write(out, c1);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(out.data()), out.size());
        if (!file)
            fail("cannot write " + path);
    }

private:
    Chain read(const std::string& shape) {
        std::istringstream text(shape);
        std::vector<int> x;
        for (std::string field; std::getline(text, field, ',');)
            x.push_back(std::stoi(field));
        if (x.size() != 6)
            fail("the shape has six numbers");
        n = x[0];
        return Chain(2 * n, x[1], x[2], x[3], x[4], x[5]);
    }

    /// The first primes, with the roots of unity of the engine: g^((q - 1) / 2n) of order 2n for the first g = 2, 3, ...
    Parameters parameters(size_t count) const {
        std::vector<NativeInteger> moduli, roots;
        for (size_t i = 0; i < count; ++i) {
            const NativeInteger q(chain.primes[i]);
            NativeInteger psi;
            for (uint64_t g = 2; psi.ModExp(NativeInteger(n), q) != q - NativeInteger(1); ++g)
                psi = NativeInteger(g).ModExp(NativeInteger((chain.primes[i] - 1) / (2 * n)), q);
            moduli.push_back(q);
            roots.push_back(psi);
        }
        return std::make_shared<ILDCRTParams<BigInteger>>(2 * n, moduli, roots);
    }

    /// A polynomial from what `value(prime number, position)` gives for each residue.
    template <typename Value>
    DCRTPoly build(const Parameters& params, Format format, Value value) const {
        DCRTPoly out(params, format, true);
        for (size_t p = 0; p < params->GetParams().size(); ++p) {
            NativePoly row(params->GetParams()[p], format, true);
            for (size_t i = 0; i < n; ++i)
                row[i] = NativeInteger(value(p, i));
            out.SetElementAtIndex(p, std::move(row));
        }
        return out;
    }

    DCRTPoly polynomial(const std::vector<int64_t>& coefficients, const Parameters& params) const {
        auto out = build(params, Format::COEFFICIENT, [&](size_t p, size_t i) {
            const auto q = static_cast<int64_t>(chain.primes[p]);
            return static_cast<uint64_t>((coefficients[i] % q + q) % q);
        });
        out.SetFormat(Format::EVALUATION);
        return out;
    }

    DCRTPoly rows(Reader& file, const Parameters& params) const {
        const size_t size  = n * RESIDUE_BITS / 8;
        const uint8_t* raw = file.bytes(size * params->GetParams().size());
        return build(params, Format::EVALUATION, [&](size_t p, size_t i) {
            uint64_t x = 0;
            for (size_t j = 0; j < RESIDUE_BITS; ++j) {
                const size_t bit = i * RESIDUE_BITS + j;
                x |= uint64_t(raw[p * size + bit / 8] >> (bit % 8) & 1) << j;
            }
            return x;
        });
    }

    DCRTPoly uniform(const uint8_t* seed, const Parameters& params) const {
        std::vector<Stream> streams;
        for (size_t p = 0; p < params->GetParams().size(); ++p)
            streams.emplace_back(seed, p);
        return build(params, Format::EVALUATION, [&](size_t p, size_t) {
            const uint64_t q = chain.primes[p];
            uint64_t mask    = 1;
            while (mask < q)
                mask = mask << 1 | 1;
            uint64_t x;
            do {
                x = streams[p].next() & mask;
            } while (x >= q);
            return x;
        });
    }

    void write(Bytes& out, const DCRTPoly& x) const {
        for (const auto& row : x.GetAllElements()) {
            Bytes raw(n * RESIDUE_BITS / 8);
            for (size_t i = 0; i < n; ++i) {
                const auto v = row[i].ConvertToInt<uint64_t>();
                for (size_t j = 0; j < RESIDUE_BITS; ++j) {
                    const size_t bit = i * RESIDUE_BITS + j;
                    raw[bit / 8] |= (v >> j & 1) << (bit % 8);
                }
            }
            out.insert(out.end(), raw.begin(), raw.end());
        }
    }

    size_t n = 0;
    Chain chain;
    std::vector<int64_t> secret;
};

}  // namespace

int main(int count, char** arguments) try {
    const std::vector<std::string> args(arguments + 1, arguments + count);
    if (args.size() != 4 || (args[0] != "slots" && args[0] != "vector"))
        fail("usage: openfhe slots|vector SHAPE SECRET CIPHERTEXT");
    const Vectors client(args[1], args[2]);
    if (args[0] == "slots") {
        std::cout.precision(17);
        for (const double x : client.slots(args[3]))
            std::cout << x << "\n";
    }
    else {
        client.encrypt(args[3], {std::istream_iterator<double>(std::cin), {}});
    }
    return 0;
}
catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
