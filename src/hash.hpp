#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

namespace sim::detail {

// FNV-1a over explicitly ordered bytes. This is a reproducibility fingerprint.
class Fingerprint {
public:
    void Integer(uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            Byte(static_cast<uint8_t>(value));
            value >>= 8;
        }
    }

    void Float(float value) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        Integer(bits);
    }

    void Text(std::string_view value) {
        Integer(value.size());
        for (unsigned char byte : value) Byte(byte);
    }

    uint64_t Value() const { return value_; }

    std::string Hex() const {
        constexpr char digits[] = "0123456789abcdef";
        std::string result(16, '0');
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = digits[(value_ >> (60 - 4 * i)) & 0xf];
        }
        return result;
    }

private:
    void Byte(uint8_t byte) { value_ = (value_ ^ byte) * 1099511628211ULL; }
    uint64_t value_{14695981039346656037ULL};
};

}  // namespace sim::detail
