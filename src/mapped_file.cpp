#include "cpu_engine/mapped_file.h"
#include <stdexcept>

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

MappedFile::MappedFile(const std::string& path) {
    HANDLE file = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL, 
        nullptr
    );

    if(file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open " + path);
    }

    LARGE_INTEGER size;
    if(!GetFileSizeEx(file, &size) || size.QuadPart == 0) {
        CloseHandle(file);
        throw std::runtime_error("empty or unreadablefile " +   path);
    }

    HANDLE mapping = CreateFileMapping(
        file,
        nullptr,
        PAGE_READONLY,
        0,
        0,
        nullptr
    );
    CloseHandle(file);
    if(!mapping) throw std::runtime_error("CreateFileMapping failed");

    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    if(!view) throw std::runtime_error("MapViewOfFile failed");

    data_ = static_cast<const uint8_t*>(view);
    size_ = static_cast<size_t>(size.QuadPart);
}

MappedFile::~MappedFile() {
    if(data_) UnmapViewOfFile(data_);
}