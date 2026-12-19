#include "cpu_engine/tokenizer.h"
#include <climits>
#include <stdexcept>
#include <utility>

namespace {

// Reads one UTF-8 character starting at s[i]
uint32_t next_char(const std::string& s, size_t i, size_t& len) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    len = 1;
    if (b < 0x80) return b;
    const size_t n = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 0;
    if (n == 0 || i + n > s.size()) return 0xFFFD;
    uint32_t c = b & (0xFFu >> (n + 1));
    for (size_t k = 1; k < n; ++k) {
        const unsigned char x = static_cast<unsigned char>(s[i + k]);
        if ((x & 0xC0) != 0x80) return 0xFFFD;
        c = (c << 6) | (x & 0x3Fu);
    }
    len = n;
    return c;
}

bool is_space(uint32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}

bool is_number(uint32_t c) {
    return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 ||
           (c >= 0xBC && c <= 0xBE) || (c >= 0x660 && c <= 0x669) ||
           (c >= 0x966 && c <= 0x96F) || (c >= 0xFF10 && c <= 0xFF19);
}

// Exact for English; a good approximation for other scripts
bool is_letter(uint32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA;
    if (c < 0x370) return c <= 0x2C1 && c != 0xD7 && c != 0xF7;
    if (is_space(c) || is_number(c)) return false;
    static const uint32_t not_letters[][2] = {
        {0x900, 0x903}, {0x93A, 0x93C}, {0x93E, 0x94F}, {0x951, 0x957},  // Hindi marks
        {0x962, 0x965}, {0x970, 0x970}, {0x2000, 0x206F}, {0x20A0, 0x20CF},
        {0x2190, 0x2BFF}, {0x2E00, 0x2E7F}, {0x3000, 0x3004}, {0x3008, 0x3020},
        {0x3030, 0x3030}, {0xE000, 0xF8FF}, {0xFE00, 0xFE4F}, {0xFF01, 0xFF0F},
        {0xFF1A, 0xFF20}, {0xFFF0, 0xFFFF}, {0x1F000, 0x1FAFF}};
    for (const auto& r : not_letters)
        if (c >= r[0] && c <= r[1]) return false;
    return true;
}

bool is_other(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }
bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }

// Length of 's 't 'm 'd 're 've 'll at position i, or 0
size_t contraction(const std::vector<uint32_t>& c, size_t i) {
    auto low = [&](size_t k) -> uint32_t {
        if (k >= c.size()) return 0;
        return c[k] >= 'A' && c[k] <= 'Z' ? c[k] + 32 : c[k];
    };
    if (c[i] != '\'') return 0;
    const uint32_t a = low(i + 1), b = low(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    return 0;
}

// Where the piece starting at i ends (follows Qwen's splitting rules)
size_t piece_end(const std::vector<uint32_t>& c, size_t i) {
    const size_t n = c.size();
    if (const size_t k = contraction(c, i)) return i + k;

    // A word, with at most one leading space or symbol
    size_t j = i;
    if (!is_letter(c[i]) && !is_number(c[i]) && !is_newline(c[i])) ++j;
    if (j < n && is_letter(c[j])) {
        while (j < n && is_letter(c[j])) ++j;
        return j;
    }
    if (is_number(c[i])) return i + 1;                 // digits go one at a time

    // Symbols, with an optional leading space and trailing newlines
    j = i;
    if (c[j] == ' ' && j + 1 < n && is_other(c[j + 1])) ++j;
    if (is_other(c[j])) {
        while (j < n && is_other(c[j])) ++j;
        while (j < n && is_newline(c[j])) ++j;
        return j;
    }

    // Whitespace
    size_t end = i, last_newline = n;
    while (end < n && is_space(c[end])) {
        if (is_newline(c[end])) last_newline = end;
        ++end;
    }
    if (last_newline != n) return last_newline + 1;
    if (end == n || end - i == 1) return end;
    return end - 1;                                    // the last space joins the next word
}

} // namespace

Tokenizer::Tokenizer(const GgufFile& g) {
    const auto& meta = g.metadata();
    tokens_ = std::get<std::vector<std::string>>(meta.at("tokenizer.ggml.tokens"));
    types_ = std::get<std::vector<int64_t>>(meta.at("tokenizer.ggml.token_type"));
    const auto& merges = std::get<std::vector<std::string>>(meta.at("tokenizer.ggml.merges"));
    if (types_.size() != tokens_.size()) throw std::runtime_error("bad token types");

    for (size_t i = 0; i < tokens_.size(); ++i) ids_.emplace(tokens_[i], static_cast<int32_t>(i));
    for (size_t i = 0; i < merges.size(); ++i) ranks_.emplace(merges[i], static_cast<int>(i));

    // The vocabulary writes every byte as a visible character (a space becomes "Ġ")
    uint32_t extra = 256;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const uint32_t c = visible ? b : extra++;
        std::string s;
        if (c < 0x80) {
            s += static_cast<char>(c);
        } else {
            s += static_cast<char>(0xC0 | (c >> 6));
            s += static_cast<char>(0x80 | (c & 0x3F));
        }
        byte_to_text_[b] = s;
        char_to_byte_[c] = static_cast<char>(b);
    }
}

void Tokenizer::bpe(const std::string& piece, std::vector<int32_t>& out) const {
    std::vector<std::string> parts;
    for (char ch : piece) parts.push_back(byte_to_text_[static_cast<unsigned char>(ch)]);

    while (parts.size() > 1) {
        size_t best = 0;
        int best_rank = INT_MAX;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const auto it = ranks_.find(parts[i] + " " + parts[i + 1]);
            if (it != ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best = i;
            }
        }
        if (best_rank == INT_MAX) break;               // nothing left to join
        parts[best] += parts[best + 1];
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    }
    for (const std::string& p : parts) {
        const auto it = ids_.find(p);
        if (it == ids_.end()) throw std::runtime_error("token not in vocabulary");
        out.push_back(it->second);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> chars;
    std::vector<size_t> pos;                           // where each character starts
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        chars.push_back(next_char(text, i, len));
        pos.push_back(i);
        i += len;
    }
    pos.push_back(text.size());

    std::vector<int32_t> out;
    for (size_t i = 0; i < chars.size();) {
        const size_t end = piece_end(chars, i);
        bpe(text.substr(pos[i], pos[end] - pos[i]), out);
        i = end;
    }
    return out;
}

std::string Tokenizer::decode(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) return "";
    const std::string& t = tokens_[static_cast<size_t>(id)];
    if (types_[static_cast<size_t>(id)] != 1) return t;   
    std::string out;
    for (size_t i = 0; i < t.size();) {
        size_t len = 1;
        const auto it = char_to_byte_.find(next_char(t, i, len));
        if (it != char_to_byte_.end()) out += it->second;
        i += len;
    }
    return out;
}

int32_t Tokenizer::special(const std::string& name) const {
    const auto it = ids_.find(name);
    if (it == ids_.end()) throw std::runtime_error("missing special token " + name);
    return it->second;
}