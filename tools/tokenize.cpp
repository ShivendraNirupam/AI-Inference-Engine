#include "cpu_engine/gguf.h"
#include "cpu_engine/tokenizer.h"
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    try {
        GgufFile g(argv[1]);
        Tokenizer tok(g);
        std::ifstream f(argv[2], std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (int32_t id : tok.encode(text)) std::printf("%d ", id);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}