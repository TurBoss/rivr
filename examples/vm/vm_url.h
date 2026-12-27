// rivr - shared RFC 3986 URL dot-segment normalization and percent/form encoding helpers
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include "examples/vm/vm_crypto.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// RFC 3986 section 5.2.4 remove_dot_segments.
[[gnu::noinline]] inline std::string vmRemoveDotSegments(std::string_view path) {
  std::string in(path), out;
  out.reserve(path.size());
  while (!in.empty()) {
    if (in.rfind("../", 0) == 0) {
      in.erase(0, 3);
    } else if (in.rfind("./", 0) == 0) {
      in.erase(0, 2);
    } else if (in.rfind("/./", 0) == 0) {
      in.replace(0, 3, "/");
    } else if (in == "/.") {
      in = "/";
    } else if (in.rfind("/../", 0) == 0 || in == "/..") {
      if (in == "/..")
        in = "/";
      else
        in.replace(0, 4, "/");
      size_t sl = out.find_last_of('/');
      out = sl == std::string::npos ? "" : out.substr(0, sl);
    } else if (in == "." || in == "..") {
      in.clear();
    } else {
      size_t pos = in[0] == '/' ? in.find('/', 1) : in.find('/');
      if (pos == std::string::npos) {
        out += in;
        in.clear();
      } else {
        out.append(in, 0, pos);
        in.erase(0, pos);
      }
    }
  }
  return out;
}

// application/x-www-form-urlencoded encoder (plusSpace: ' ' -> '+').
[[gnu::noinline]] inline std::string vmUrlEncodeForm(std::string_view s, bool plusSpace = true) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
        c == '.' || c == '*') {
      out.push_back((char)c);
    } else if (plusSpace && c == ' ') {
      out.push_back('+');
    } else {
      out.push_back('%');
      out.push_back(kHex[c >> 4]);
      out.push_back(kHex[c & 15]);
    }
  }
  return out;
}

// Percent / form decoder (strict: returns false on malformed %XX when strict=true).
[[gnu::noinline]] inline bool vmUrlPercentDecode(std::string_view s, std::string& out, bool plusSpace = false,
                                                 bool strict = false) {
  out.clear();
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); i++) {
    if (plusSpace && s[i] == '+') {
      out.push_back(' ');
    } else if (s[i] == '%') {
      if (i + 2 >= s.size()) {
        if (strict)
          return false;
        out.push_back('%');
        continue;
      }
      int hi = vmHexVal((uint8_t)s[i + 1]), lo = vmHexVal((uint8_t)s[i + 2]);
      if (hi < 0 || lo < 0) {
        if (strict)
          return false;
        out.push_back('%');
        continue;
      }
      out.push_back((char)((hi << 4) | lo));
      i += 2;
    } else {
      out.push_back(s[i]);
    }
  }
  return true;
}

inline int vmDefaultPortForScheme(std::string_view scheme) {
  if (scheme == "http" || scheme == "http:" || scheme == "ws" || scheme == "ws:")
    return 80;
  if (scheme == "https" || scheme == "https:" || scheme == "wss" || scheme == "wss:")
    return 443;
  if (scheme == "ftp" || scheme == "ftp:")
    return 21;
  return -1;
}
