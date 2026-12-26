// rivr - proof-of-concept Java VM (.class loader + interpreter + RIR method JIT)
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/link.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

enum JType : uint8_t { JT_VOID,
                       JT_INT,
                       JT_LONG,
                       JT_FLOAT,
                       JT_DOUBLE,
                       JT_REF };

static bool isCat2(JType t) { return t == JT_LONG || t == JT_DOUBLE; }
static u8 toIRType(JType t) { return t == JT_VOID ? IT_VOID : t == JT_FLOAT ? IT_F32
                                                          : t == JT_DOUBLE  ? IT_F64
                                                                            : IT_W; }
static int irKind(u8 ty) { return ty == IT_F32 ? 1 : ty == IT_F64 ? 2
                                                                  : 0; }

struct JVal {
  uint64_t u = 0;
  JType ty = JT_VOID;
  static JVal ofInt(int32_t v) { return {(uint64_t)(int64_t)v, JT_INT}; }
  static JVal ofLong(int64_t v) { return {(uint64_t)v, JT_LONG}; }
  static JVal ofFloat(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, 4);
    return {b, JT_FLOAT};
  }
  static JVal ofDouble(double v) {
    uint64_t b = 0;
    memcpy(&b, &v, 8);
    return {b, JT_DOUBLE};
  }
  static JVal ofRef(void* p) { return {(uint64_t)(uintptr_t)p, JT_REF}; }
  int32_t i() const { return (int32_t)u; }
  int64_t l() const { return (int64_t)u; }
  float f() const {
    float v = 0;
    uint32_t b = (uint32_t)u;
    memcpy(&v, &b, 4);
    return v;
  }
  double d() const {
    double v = 0;
    memcpy(&v, &u, 8);
    return v;
  }
  void* p() const { return (void*)(uintptr_t)u; }
};

// 16-byte object/array header so double[] elements start 16-byte aligned for SIMD.
struct alignas(16) JHeader {
  uint32_t kind;  // 0 = class instance, 4..11 = JVM atype
  int32_t len;    // array length (offset 4)
  void* cls;      // JClass* for instances
};
static_assert(offsetof(JHeader, len) == 4 && sizeof(JHeader) == 16, "JHeader layout");

struct ElemDesc {
  uint8_t shift;
  bool sign;
  JType ty;
};
static constexpr ElemDesc kArrElem[8] = {
    {2, true, JT_INT},
    {3, true, JT_LONG},
    {2, true, JT_FLOAT},
    {3, true, JT_DOUBLE},
    {3, false, JT_REF},
    {0, true, JT_INT},
    {1, false, JT_INT},
    {1, true, JT_INT},
};
// Result JType for conversion opcodes 0x85 (i2l) .. 0x93 (i2s).
static constexpr JType kConvTy[15] = {
    JT_LONG,
    JT_FLOAT,
    JT_DOUBLE,
    JT_INT,
    JT_FLOAT,
    JT_DOUBLE,
    JT_INT,
    JT_LONG,
    JT_DOUBLE,
    JT_INT,
    JT_LONG,
    JT_FLOAT,
    JT_INT,
    JT_INT,
    JT_INT,
};
static uint32_t atypeSize(uint8_t a) {
  static constexpr uint8_t sz[] = {0, 0, 0, 0, 1, 2, 4, 8, 1, 2, 4, 8};
  return a < sizeof(sz) && sz[a] ? sz[a] : 8;
}

static std::vector<void*> gHeap;
static void jvmHeapFree() {
  for (void* p : gHeap)
    free(p);
  gHeap.clear();
}
static void jvmThrowOob(int32_t kind, int32_t idx, int32_t len) {
  if (kind == 0)
    fprintf(stderr, "jvm: NullPointerException\n");
  else if (kind == 1)
    fprintf(stderr, "jvm: ArrayIndexOutOfBoundsException: index %d, length %d\n", idx, len);
  else
    fprintf(stderr, "jvm: ArithmeticException: / by zero\n");
  exit(1);
}
static void* jvmNewArray(int32_t atype, int32_t len) {
  if (len < 0)
    jvmThrowOob(1, len, 0);
  JHeader* h = (JHeader*)calloc(1, sizeof(JHeader) + (size_t)len * atypeSize((uint8_t)atype));
  if (!h)
    exit(1);
  h->kind = (uint32_t)atype;
  h->len = len;
  gHeap.push_back(h);
  return h;
}
static void jvmPrintlnI(int32_t v) { printf("%d\n", v); }
static void jvmPrintlnL(int64_t v) { printf("%lld\n", (long long)v); }
static void jvmPrintlnF(float v) { printf("%g\n", (double)v); }
static void jvmPrintlnD(double v) { printf("%.15g\n", v); }
static void jvmPrintlnS(const char* s) { printf("%s\n", s ? s : "null"); }
static void jvmPrintlnV() { printf("\n"); }

// --- Standard JVM .class binary model & parser (0xCAFEBABE, big-endian) ---

enum CpTag : uint8_t {
  CP_Utf8 = 1,
  CP_Integer = 3,
  CP_Float = 4,
  CP_Long = 5,
  CP_Double = 6,
  CP_Class = 7,
  CP_String = 8,
  CP_Fieldref = 9,
  CP_Methodref = 10,
  CP_InterfaceMethodref = 11,
  CP_NameAndType = 12,
};

struct CpEntry {
  uint8_t tag = 0;
  uint32_t u1 = 0, u2 = 0;
  int64_t i64 = 0;
  float f32 = 0;
  double f64 = 0;
  std::string str;
};

struct JField {
  uint16_t flags = 0;
  std::string name, desc;
  JType ty = JT_INT;
  uint8_t size = 4;
  bool isSigned = true, isStatic = false;
  uint32_t offset = 0;
};

struct JMethod {
  uint16_t flags = 0, maxStack = 0, maxLocals = 0;
  std::string name, desc, symName;
  std::vector<JType> params;
  JType ret = JT_VOID;
  std::vector<uint8_t> code;
  bool isStatic = false;
  uint32_t irFuncIdx = ~0u;
  void* jitFn = nullptr;
};

struct JClass {
  std::string name, superName;
  std::vector<CpEntry> cp;
  std::vector<JField> fields;
  std::vector<JMethod> methods;
  uint32_t instSize = sizeof(JHeader);
  std::vector<uint64_t> statics;

  const std::string& utf8(uint16_t i) const {
    static const std::string empty;
    return i < cp.size() && cp[i].tag == CP_Utf8 ? cp[i].str : empty;
  }
  const std::string& className(uint16_t i) const {
    static const std::string empty;
    return i < cp.size() && cp[i].tag == CP_Class ? utf8((uint16_t)cp[i].u1) : empty;
  }
  void memberRef(uint16_t i, std::string& cls, std::string& nm, std::string& ds) const {
    if (i >= cp.size())
      return;
    cls = className((uint16_t)cp[i].u1);
    uint16_t nt = (uint16_t)cp[i].u2;
    if (nt < cp.size() && cp[nt].tag == CP_NameAndType) {
      nm = utf8((uint16_t)cp[nt].u1);
      ds = utf8((uint16_t)cp[nt].u2);
    }
  }
};

static void* jvmNewObj(void* clsPtr) {
  JClass* cls = (JClass*)clsPtr;
  JHeader* h = (JHeader*)calloc(1, cls->instSize);
  if (!h)
    exit(1);
  h->cls = cls;
  gHeap.push_back(h);
  return h;
}

static JType parseFieldType(const std::string& d, size_t& pos, uint8_t* sz = nullptr, bool* sgn = nullptr) {
  auto set = [&](uint8_t s, bool sg) {
    if (sz)
      *sz = s;
    if (sgn)
      *sgn = sg;
  };
  if (pos >= d.size())
    return JT_VOID;
  char c = d[pos++];
  if (c == '[') {
    while (pos < d.size() && d[pos] == '[')
      pos++;
    if (pos < d.size() && d[pos] == 'L')
      while (pos < d.size() && d[pos] != ';')
        pos++;
    if (pos < d.size())
      pos++;
    return set(8, false), JT_REF;
  }
  if (c == 'L') {
    while (pos < d.size() && d[pos] != ';')
      pos++;
    if (pos < d.size())
      pos++;
    return set(8, false), JT_REF;
  }
  switch (c) {
  case 'B': return set(1, true), JT_INT;
  case 'Z': return set(1, false), JT_INT;
  case 'C': return set(2, false), JT_INT;
  case 'S': return set(2, true), JT_INT;
  case 'I': return set(4, true), JT_INT;
  case 'J': return set(8, true), JT_LONG;
  case 'F': return set(4, true), JT_FLOAT;
  case 'D': return set(8, true), JT_DOUBLE;
  default: return set(0, false), JT_VOID;
  }
}

static bool parseMethodDesc(const std::string& desc, std::vector<JType>& params, JType& ret) {
  if (desc.empty() || desc[0] != '(')
    return false;
  size_t pos = 1;
  while (pos < desc.size() && desc[pos] != ')')
    params.push_back(parseFieldType(desc, pos));
  if (pos >= desc.size() || desc[pos++] != ')')
    return false;
  ret = parseFieldType(desc, pos);
  return true;
}

struct BinReader {
  const uint8_t* p;
  size_t n, pos = 0;
  bool ok = true;
  uint8_t u1() { return pos < n ? p[pos++] : (ok = false, 0); }
  uint16_t u2() {
    uint16_t hi = u1();
    return (uint16_t)((hi << 8) | u1());
  }
  uint32_t u4() {
    uint32_t hi = u2();
    return (hi << 16) | u2();
  }
  uint64_t u8() {
    uint64_t hi = u4();
    return (hi << 32) | u4();
  }
  void skip(size_t k) {
    if (pos + k > n)
      ok = false;
    else
      pos += k;
  }
  std::string str(size_t k) {
    if (pos + k > n)
      return ok = false, std::string();
    std::string s((const char*)(p + pos), k);
    pos += k;
    return s;
  }
};

static bool parseClassFile(const uint8_t* data, size_t len, JClass& c) {
  BinReader r{data, len};
  if (r.u4() != 0xCAFEBABEu)
    return false;
  r.skip(4);  // minor, major
  uint16_t cpCount = r.u2();
  c.cp.assign(cpCount, CpEntry{});
  for (uint16_t i = 1; i < cpCount && r.ok; i++) {
    uint8_t tag = r.u1();
    c.cp[i].tag = tag;
    if (tag == CP_Utf8)
      c.cp[i].str = r.str(r.u2());
    else if (tag == CP_Integer)
      c.cp[i].i64 = (int32_t)r.u4();
    else if (tag == CP_Float) {
      uint32_t b = r.u4();
      memcpy(&c.cp[i].f32, &b, 4);
    } else if (tag == CP_Long) {
      c.cp[i].i64 = (int64_t)r.u8();
      i++;  // 2-slot CP entry
    } else if (tag == CP_Double) {
      uint64_t b = r.u8();
      memcpy(&c.cp[i].f64, &b, 8);
      i++;  // 2-slot CP entry
    } else if (tag == CP_Class || tag == CP_String || tag == 16 || tag == 19 || tag == 20)
      c.cp[i].u1 = r.u2();
    else if ((tag >= CP_Fieldref && tag <= CP_NameAndType) || tag == 17 || tag == 18) {
      c.cp[i].u1 = r.u2();
      c.cp[i].u2 = r.u2();
    } else if (tag == 15)
      r.skip(3);
    else
      return false;
  }
  r.u2();  // access_flags
  uint16_t thisCls = r.u2(), superCls = r.u2();
  c.name = c.className(thisCls);
  c.superName = superCls ? c.className(superCls) : "";
  r.skip((size_t)r.u2() * 2);

  uint32_t off = sizeof(JHeader);
  for (uint16_t nf = r.u2(); nf-- && r.ok;) {
    JField f;
    f.flags = r.u2();
    f.name = c.utf8(r.u2());
    f.desc = c.utf8(r.u2());
    f.isStatic = (f.flags & 0x0008u) != 0;
    size_t p = 0;
    f.ty = parseFieldType(f.desc, p, &f.size, &f.isSigned);
    if (f.isStatic) {
      f.offset = (uint32_t)c.statics.size();
      c.statics.push_back(0);
    } else {
      off = (off + f.size - 1) & ~(uint32_t)(f.size - 1);
      f.offset = off;
      off += f.size;
    }
    for (uint16_t na = r.u2(); na-- && r.ok;) {
      r.u2();
      r.skip(r.u4());
    }
    c.fields.push_back(std::move(f));
  }
  c.instSize = (off + 7u) & ~7u;

  for (uint16_t nm = r.u2(); nm-- && r.ok;) {
    JMethod m;
    m.flags = r.u2();
    m.name = c.utf8(r.u2());
    m.desc = c.utf8(r.u2());
    m.isStatic = (m.flags & 0x0008u) != 0;
    parseMethodDesc(m.desc, m.params, m.ret);
    for (uint16_t na = r.u2(); na-- && r.ok;) {
      std::string an = c.utf8(r.u2());
      uint32_t alen = r.u4();
      size_t end = r.pos + alen;
      if (an == "Code") {
        m.maxStack = r.u2();
        m.maxLocals = r.u2();
        uint32_t clen = r.u4();
        if (r.pos + clen <= r.n) {
          m.code.assign(r.p + r.pos, r.p + r.pos + clen);
          r.pos += clen;
        } else
          r.ok = false;
      }
      if (end <= r.n)
        r.pos = end;
      else
        r.ok = false;
    }
    c.methods.push_back(std::move(m));
  }
  return r.ok;
}

struct JvmRuntime {
  std::vector<std::unique_ptr<JClass>> classes;
  JClass* loadBytes(const uint8_t* data, size_t len) {
    auto cls = std::make_unique<JClass>();
    if (!parseClassFile(data, len, *cls))
      return nullptr;
    JClass* ptr = cls.get();
    classes.push_back(std::move(cls));
    return ptr;
  }
  JClass* loadFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f)
      return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0)
      return fclose(f), nullptr;
    std::vector<uint8_t> buf((size_t)sz);
    size_t got = fread(buf.data(), 1, (size_t)sz, f);
    fclose(f);
    return got == (size_t)sz ? loadBytes(buf.data(), buf.size()) : nullptr;
  }
  JClass* findClass(const std::string& n) {
    for (auto& c : classes)
      if (c->name == n)
        return c.get();
    return nullptr;
  }
  JMethod* findMethod(JClass* c, const std::string& n, const std::string& d) {
    if (c)
      for (auto& m : c->methods)
        if (m.name == n && (d.empty() || m.desc == d))
          return &m;
    return nullptr;
  }
  JField* findField(JClass* c, const std::string& n) {
    if (c)
      for (auto& f : c->fields)
        if (f.name == n)
          return &f;
    return nullptr;
  }
};

static uint16_t rdU2(const uint8_t* c, size_t p) { return (uint16_t)((c[p] << 8) | c[p + 1]); }
static int16_t rdS2(const uint8_t* c, size_t p) { return (int16_t)rdU2(c, p); }
static int32_t rdS4(const uint8_t* c, size_t p) {
  return (int32_t)(((uint32_t)c[p] << 24) | ((uint32_t)c[p + 1] << 16) | ((uint32_t)c[p + 2] << 8) | c[p + 3]);
}
static int32_t f2iJava(double v) { return std::isnan(v) ? 0 : v >= (double)INT32_MAX ? INT32_MAX
                                                          : v <= (double)INT32_MIN   ? INT32_MIN
                                                                                     : (int32_t)v; }
static int64_t f2lJava(double v) { return std::isnan(v) ? 0 : v >= 9223372036854775808.0 ? INT64_MAX
                                                          : v <= -9223372036854775808.0  ? INT64_MIN
                                                                                         : (int64_t)v; }

// --- JVM Bytecode Interpreter ---

static JVal interpret(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args) {
  std::vector<JVal> loc(std::max<size_t>(m.maxLocals + 2, 8)), stk;
  stk.reserve(m.maxStack + 4);
  for (size_t s = 0, i = 0; i < args.size(); i++) {
    loc[s] = args[i];
    s += isCat2(args[i].ty) ? 2 : 1;
  }
  auto push = [&](JVal v) { stk.push_back(v); };
  auto pop = [&]() { JVal v = stk.back(); stk.pop_back(); return v; };
  auto checkArr = [](void* p, int32_t idx) -> uint8_t* {
    if (!p)
      jvmThrowOob(0, 0, 0);
    JHeader* h = (JHeader*)p;
    if ((uint32_t)idx >= (uint32_t)h->len)
      jvmThrowOob(1, idx, h->len);
    return (uint8_t*)(h + 1);
  };
  auto loadCp = [&](uint16_t idx) {
    const CpEntry& e = cls.cp[idx];
    if (e.tag == CP_Integer)
      push(JVal::ofInt((int32_t)e.i64));
    else if (e.tag == CP_Float)
      push(JVal::ofFloat(e.f32));
    else if (e.tag == CP_Long)
      push(JVal::ofLong(e.i64));
    else if (e.tag == CP_Double)
      push(JVal::ofDouble(e.f64));
    else if (e.tag == CP_String)
      push(JVal::ofRef((void*)cls.utf8((uint16_t)e.u1).c_str()));
  };

  const uint8_t* code = m.code.data();
  for (size_t pc = 0, len = m.code.size(); pc < len;) {
    uint8_t op = code[pc];
    if (op >= 0x02 && op <= 0x0f) {
      push(op <= 0x08 ? JVal::ofInt((int32_t)op - 3) : op <= 0x0a ? JVal::ofLong(op - 9)
                                                   : op <= 0x0d   ? JVal::ofFloat((float)(op - 0x0b))
                                                                  : JVal::ofDouble((double)(op - 0x0e)));
      pc++;
    } else if (op >= 0x15 && op <= 0x19) {
      push(loc[code[pc + 1]]);
      pc += 2;
    } else if (op >= 0x1a && op <= 0x2d) {
      push(loc[(op - 0x1a) & 3]);
      pc++;
    } else if (op >= 0x36 && op <= 0x3a) {
      loc[code[pc + 1]] = pop();
      pc += 2;
    } else if (op >= 0x3b && op <= 0x4e) {
      loc[(op - 0x3b) & 3] = pop();
      pc++;
    } else if (op >= 0x2e && op <= 0x35) {
      int32_t i = pop().i();
      const ElemDesc& e = kArrElem[op - 0x2e];
      uint8_t* a = checkArr(pop().p(), i) + ((size_t)i << e.shift);
      if (e.ty == JT_INT)
        push(JVal::ofInt(e.shift == 0 ? *(int8_t*)a : e.shift == 1 ? (e.sign ? *(int16_t*)a : *(uint16_t*)a)
                                                                   : *(int32_t*)a));
      else if (e.ty == JT_FLOAT) {
        float v = 0;
        memcpy(&v, a, 4);
        push(JVal::ofFloat(v));
      } else {
        uint64_t v = 0;
        memcpy(&v, a, 8);
        push(JVal{v, e.ty});
      }
      pc++;
    } else if (op >= 0x4f && op <= 0x56) {
      JVal v = pop();
      int32_t i = pop().i();
      uint32_t sh = kArrElem[op - 0x4f].shift;
      uint8_t* dst = checkArr(pop().p(), i) + ((size_t)i << sh);
      if (sh == 0)
        *(uint8_t*)dst = (uint8_t)v.u;
      else if (sh == 1)
        *(uint16_t*)dst = (uint16_t)v.u;
      else if (sh == 2) {
        uint32_t w = (uint32_t)v.u;
        memcpy(dst, &w, 4);
      } else
        memcpy(dst, &v.u, 8);
      pc++;
    } else if (op >= 0x60 && op <= 0x73) {
      int k = (op - 0x60) >> 2, s = (op - 0x60) & 3;
      JVal b = pop(), a = pop();
      if (s == 0) {
        uint32_t ua = (uint32_t)a.i(), ub = (uint32_t)b.i();
        int32_t r = 0;
        if (k == 0)
          r = (int32_t)(ua + ub);
        else if (k == 1)
          r = (int32_t)(ua - ub);
        else if (k == 2)
          r = (int32_t)(ua * ub);
        else {
          if (!b.i())
            jvmThrowOob(2, 0, 0);
          r = (a.i() == INT32_MIN && b.i() == -1) ? (k == 3 ? INT32_MIN : 0) : (k == 3 ? a.i() / b.i() : a.i() % b.i());
        }
        push(JVal::ofInt(r));
      } else if (s == 1) {
        uint64_t ua = (uint64_t)a.l(), ub = (uint64_t)b.l();
        int64_t r = 0;
        if (k == 0)
          r = (int64_t)(ua + ub);
        else if (k == 1)
          r = (int64_t)(ua - ub);
        else if (k == 2)
          r = (int64_t)(ua * ub);
        else {
          if (!b.l())
            jvmThrowOob(2, 0, 0);
          r = (a.l() == INT64_MIN && b.l() == -1) ? (k == 3 ? INT64_MIN : 0) : (k == 3 ? a.l() / b.l() : a.l() % b.l());
        }
        push(JVal::ofLong(r));
      } else if (s == 2)
        push(JVal::ofFloat(k == 0 ? a.f() + b.f() : k == 1 ? a.f() - b.f()
                                                : k == 2   ? a.f() * b.f()
                                                : k == 3   ? a.f() / b.f()
                                                           : fmodf(a.f(), b.f())));
      else
        push(JVal::ofDouble(k == 0 ? a.d() + b.d() : k == 1 ? a.d() - b.d()
                                                 : k == 2   ? a.d() * b.d()
                                                 : k == 3   ? a.d() / b.d()
                                                            : fmod(a.d(), b.d())));
      pc++;
    } else if (op >= 0x74 && op <= 0x77) {
      JVal a = pop();
      push(op == 0x74 ? JVal::ofInt((int32_t)(0u - (uint32_t)a.i())) : op == 0x75 ? JVal::ofLong((int64_t)(0ull - (uint64_t)a.l()))
                                                                   : op == 0x76   ? JVal::ofFloat(-a.f())
                                                                                  : JVal::ofDouble(-a.d()));
      pc++;
    } else if (op >= 0x78 && op <= 0x83) {
      JVal b = pop(), a = pop();
      if (!(op & 1)) {
        int32_t x = a.i(), y = b.i();
        int32_t r = op == 0x78 ? (int32_t)((uint32_t)x << (y & 31)) : op == 0x7a ? (x >> (y & 31))
                                                                  : op == 0x7c   ? (int32_t)((uint32_t)x >> (y & 31))
                                                                  : op == 0x7e   ? (x & y)
                                                                  : op == 0x80   ? (x | y)
                                                                                 : (x ^ y);
        push(JVal::ofInt(r));
      } else {
        int64_t x = a.l(), y = op <= 0x7d ? (int64_t)b.i() : b.l();
        int64_t r = op == 0x79 ? (int64_t)((uint64_t)x << (y & 63)) : op == 0x7b ? (x >> (y & 63))
                                                                  : op == 0x7d   ? (int64_t)((uint64_t)x >> (y & 63))
                                                                  : op == 0x7f   ? (x & y)
                                                                  : op == 0x81   ? (x | y)
                                                                                 : (x ^ y);
        push(JVal::ofLong(r));
      }
      pc++;
    } else if (op >= 0x85 && op <= 0x93) {
      JVal a = pop();
      JVal r = op == 0x85 ? JVal::ofLong(a.i()) : op == 0x86 ? JVal::ofFloat((float)a.i())
                                              : op == 0x87   ? JVal::ofDouble((double)a.i())
                                              : op == 0x88   ? JVal::ofInt((int32_t)a.l())
                                              : op == 0x89   ? JVal::ofFloat((float)a.l())
                                              : op == 0x8a   ? JVal::ofDouble((double)a.l())
                                              : op == 0x8b   ? JVal::ofInt(f2iJava(a.f()))
                                              : op == 0x8c   ? JVal::ofLong(f2lJava(a.f()))
                                              : op == 0x8d   ? JVal::ofDouble((double)a.f())
                                              : op == 0x8e   ? JVal::ofInt(f2iJava(a.d()))
                                              : op == 0x8f   ? JVal::ofLong(f2lJava(a.d()))
                                              : op == 0x90   ? JVal::ofFloat((float)a.d())
                                              : op == 0x91   ? JVal::ofInt((int8_t)a.i())
                                              : op == 0x92   ? JVal::ofInt((uint16_t)a.i())
                                                             : JVal::ofInt((int16_t)a.i());
      push(r);
      pc++;
    } else if (op >= 0x94 && op <= 0x98) {
      JVal b = pop(), a = pop();
      int32_t r = op == 0x94   ? (a.l() > b.l() ? 1 : a.l() < b.l() ? -1
                                                                    : 0)
                  : op == 0x95 ? (a.f() > b.f() ? 1 : a.f() == b.f() ? 0
                                                                     : -1)
                  : op == 0x96 ? (a.f() < b.f() ? -1 : a.f() == b.f() ? 0
                                                                      : 1)
                  : op == 0x97 ? (a.d() > b.d() ? 1 : a.d() == b.d() ? 0
                                                                     : -1)
                               : (a.d() < b.d() ? -1 : a.d() == b.d() ? 0
                                                                      : 1);
      push(JVal::ofInt(r));
      pc++;
    } else if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
      int32_t a = 0, b = 0;
      if (op <= 0x9e)
        a = pop().i();
      else if (op <= 0xa4) {
        b = pop().i();
        a = pop().i();
      } else if (op <= 0xa6) {
        void *pb = pop().p(), *pa = pop().p();
        a = (pa != pb);
      } else
        a = (pop().p() != nullptr);
      int k = op == 0xc6 ? 0 : op == 0xc7 ? 1
                           : op <= 0x9e   ? op - 0x99
                           : op <= 0xa4   ? op - 0x9f
                                          : op - 0xa5;
      bool t = k == 0 ? a == b : k == 1 ? a != b
                             : k == 2   ? a < b
                             : k == 3   ? a >= b
                             : k == 4   ? a > b
                                        : a <= b;
      pc = t ? (size_t)((intptr_t)pc + rdS2(code, pc + 1)) : pc + 3;
    } else if (op == 0x00) {
      pc++;
    } else if (op == 0x01) {
      push(JVal::ofRef(nullptr));
      pc++;
    } else if (op == 0x10) {
      push(JVal::ofInt((int8_t)code[pc + 1]));
      pc += 2;
    } else if (op == 0x11) {
      push(JVal::ofInt(rdS2(code, pc + 1)));
      pc += 3;
    } else if (op == 0x12) {
      loadCp(code[pc + 1]);
      pc += 2;
    } else if (op == 0x13 || op == 0x14) {
      loadCp(rdU2(code, pc + 1));
      pc += 3;
    } else if (op == 0x57) {
      pop();
      pc++;
    } else if (op == 0x58) {
      if (!isCat2(pop().ty))
        pop();
      pc++;
    } else if (op == 0x59) {
      push(stk.back());
      pc++;
    } else if (op == 0x5a) {
      JVal a = pop(), b = pop();
      push(a);
      push(b);
      push(a);
      pc++;
    } else if (op == 0x5c) {
      if (isCat2(stk.back().ty))
        push(stk.back());
      else {
        JVal a = stk[stk.size() - 1], b = stk[stk.size() - 2];
        push(b);
        push(a);
      }
      pc++;
    } else if (op == 0x5f) {
      std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
      pc++;
    } else if (op == 0x84) {
      loc[code[pc + 1]] = JVal::ofInt((int32_t)((uint32_t)loc[code[pc + 1]].i() + (uint32_t)(int32_t)(int8_t)code[pc + 2]));
      pc += 3;
    } else if (op == 0xa7 || op == 0xc8) {
      pc = (size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1)));
    } else if (op == 0xaa || op == 0xab) {
      size_t p = (pc + 4) & ~(size_t)3;
      int32_t def = rdS4(code, p), k = pop().i(), off = def;
      if (op == 0xaa) {
        int32_t lo = rdS4(code, p + 4), hi = rdS4(code, p + 8);
        if (k >= lo && k <= hi)
          off = rdS4(code, p + 12 + (size_t)(k - lo) * 4);
      } else {
        for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
          if (rdS4(code, p + 8 + (size_t)i * 8) == k) {
            off = rdS4(code, p + 12 + (size_t)i * 8);
            break;
          }
      }
      pc = (size_t)((intptr_t)pc + off);
    } else if (op >= 0xac && op <= 0xb0) {
      return pop();
    } else if (op == 0xb1) {
      return {};
    } else if (op == 0xb2 || op == 0xb3) {
      std::string cn, fn, fd;
      cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
      if (op == 0xb2 && cn == "java/lang/System" && fn == "out")
        push(JVal::ofRef((void*)(uintptr_t)1));
      else {
        JClass* tc = rt.findClass(cn);
        JField* jf = rt.findField(tc, fn);
        if (op == 0xb2)
          push(JVal{tc->statics[jf->offset], jf->ty});
        else
          tc->statics[jf->offset] = pop().u;
      }
      pc += 3;
    } else if (op == 0xb4 || op == 0xb5) {
      std::string cn, fn, fd;
      cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
      JClass* tc = rt.findClass(cn);
      JField* jf = rt.findField(tc, fn);
      if (op == 0xb4) {
        uint8_t* obj = (uint8_t*)pop().p();
        if (!obj)
          jvmThrowOob(0, 0, 0);
        uint8_t* a = obj + jf->offset;
        if (jf->ty == JT_INT)
          push(JVal::ofInt(jf->size == 1 ? (jf->isSigned ? *(int8_t*)a : *(uint8_t*)a) : jf->size == 2 ? (jf->isSigned ? *(int16_t*)a : *(uint16_t*)a)
                                                                                                       : *(int32_t*)a));
        else if (jf->ty == JT_FLOAT) {
          float v = 0;
          memcpy(&v, a, 4);
          push(JVal::ofFloat(v));
        } else {
          uint64_t v = 0;
          memcpy(&v, a, 8);
          push(JVal{v, jf->ty});
        }
      } else {
        JVal val = pop();
        uint8_t* obj = (uint8_t*)pop().p();
        if (!obj)
          jvmThrowOob(0, 0, 0);
        uint8_t* dst = obj + jf->offset;
        if (jf->size == 1)
          *(uint8_t*)dst = (uint8_t)val.u;
        else if (jf->size == 2)
          *(uint16_t*)dst = (uint16_t)val.u;
        else if (jf->size == 4) {
          uint32_t w = (uint32_t)val.u;
          memcpy(dst, &w, 4);
        } else
          memcpy(dst, &val.u, 8);
      }
      pc += 3;
    } else if (op >= 0xb6 && op <= 0xb8) {
      std::string cn, mn, md;
      cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
      std::vector<JType> pty;
      JType rty = JT_VOID;
      parseMethodDesc(md, pty, rty);
      std::vector<JVal> ca(pty.size() + (op != 0xb8 ? 1 : 0));
      for (size_t k = ca.size(); k-- > 0;)
        ca[k] = pop();
      if (cn == "java/lang/Object" && mn == "<init>") {
      } else if (cn == "java/io/PrintStream" && mn == "println") {
        if (pty.empty())
          jvmPrintlnV();
        else if (pty[0] == JT_INT)
          jvmPrintlnI(ca[1].i());
        else if (pty[0] == JT_LONG)
          jvmPrintlnL(ca[1].l());
        else if (pty[0] == JT_FLOAT)
          jvmPrintlnF(ca[1].f());
        else if (pty[0] == JT_DOUBLE)
          jvmPrintlnD(ca[1].d());
        else
          jvmPrintlnS((const char*)ca[1].p());
      } else {
        JClass* tc = rt.findClass(cn);
        JMethod* tm = rt.findMethod(tc, mn, md);
        if (!tc || !tm) {
          fprintf(stderr, "jvm: unresolved %s.%s%s\n", cn.c_str(), mn.c_str(), md.c_str());
          exit(1);
        }
        JVal res = interpret(rt, *tc, *tm, ca);
        if (rty != JT_VOID)
          push(res);
      }
      pc += 3;
    } else if (op == 0xbb) {
      JClass* tc = rt.findClass(cls.className(rdU2(code, pc + 1)));
      if (!tc) {
        fprintf(stderr, "jvm: unresolved class\n");
        exit(1);
      }
      push(JVal::ofRef(jvmNewObj(tc)));
      pc += 3;
    } else if (op == 0xbc) {
      push(JVal::ofRef(jvmNewArray(code[pc + 1], pop().i())));
      pc += 2;
    } else if (op == 0xbe) {
      JHeader* h = (JHeader*)pop().p();
      if (!h)
        jvmThrowOob(0, 0, 0);
      push(JVal::ofInt(h->len));
      pc++;
    } else {
      fprintf(stderr, "jvm: unsupported opcode 0x%02x at pc=%zu\n", op, pc);
      exit(1);
    }
  }
  return {};
}

// --- RIR Method JIT Compiler (librivr.a) ---

static size_t instrLen(const uint8_t* code, size_t pc) {
  uint8_t op = code[pc];
  if (op == 0x10 || op == 0x12 || op == 0xbc || (op >= 0x15 && op <= 0x19) || (op >= 0x36 && op <= 0x3a))
    return 2;
  if (op == 0x11 || op == 0x13 || op == 0x14 || op == 0x84 || (op >= 0x99 && op <= 0xa7) ||
      (op >= 0xb2 && op <= 0xb8) || op == 0xbb || op == 0xc6 || op == 0xc7)
    return 3;
  if (op == 0xc8)
    return 5;
  if (op == 0xaa) {
    size_t p = (pc + 4) & ~(size_t)3;
    return (p + 12 + (size_t)(rdS4(code, p + 8) - rdS4(code, p + 4) + 1) * 4) - pc;
  }
  if (op == 0xab) {
    size_t p = (pc + 4) & ~(size_t)3;
    return (p + 8 + (size_t)rdS4(code, p + 4) * 8) - pc;
  }
  return 1;
}

struct JvmJit {
  IRModule M;
  JitImage img;
  Obj obj;
  uint32_t fnNewArray = 0, fnNewObj = 0, fnThrowOob = 0;
  uint32_t fnPrI = 0, fnPrL = 0, fnPrF = 0, fnPrD = 0, fnPrS = 0, fnPrV = 0;

  IRFunc* addIRFunc(const std::string& name, u8 retTy, std::initializer_list<u8> params, bool exported) {
    IRFunc* f = M.A.make<IRFunc>();
    f->name = strtab.intern(name.c_str());
    f->index = M.funcs.n;
    f->retTy = retTy;
    f->retVal = retTy != IT_VOID;
    f->exported = exported;
    for (u8 t : params)
      f->paramTy.push(t);
    f->nparams = f->paramTy.n;
    M.funcs.push(f);
    return f;
  }

  bool lowerMethod(JvmRuntime& rt, JClass& cls, JMethod& m, IRFunc* f) {
    const uint8_t* code = m.code.data();
    size_t len = m.code.size();
    if (!len)
      return false;

    // 1. Discover basic block leaders from branch and switch targets.
    std::vector<uint8_t> isLeader(len, 0);
    isLeader[0] = 1;
    auto mark = [&](size_t t) { if (t < len) isLeader[t] = 1; };
    for (size_t pc = 0; pc < len;) {
      uint8_t op = code[pc];
      size_t nxt = pc + instrLen(code, pc);
      if ((op >= 0x99 && op <= 0xa7) || op == 0xc6 || op == 0xc7 || op == 0xc8) {
        mark((size_t)((intptr_t)pc + (op == 0xc8 ? rdS4(code, pc + 1) : rdS2(code, pc + 1))));
        mark(nxt);
      } else if (op == 0xaa || op == 0xab) {
        size_t p = (pc + 4) & ~(size_t)3;
        mark((size_t)((intptr_t)pc + rdS4(code, p)));
        if (op == 0xaa)
          for (int32_t i = 0, n = rdS4(code, p + 8) - rdS4(code, p + 4); i <= n; i++)
            mark((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4)));
        else
          for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
            mark((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8)));
        mark(nxt);
      } else if (op >= 0xac && op <= 0xb1)
        mark(nxt);
      pc = nxt;
    }

    std::vector<size_t> blkPc;
    std::vector<int> pcToBlk(len, -1);
    for (size_t pc = 0; pc < len; pc++)
      if (isLeader[pc]) {
        pcToBlk[pc] = (int)blkPc.size();
        blkPc.push_back(pc);
      }
    size_t nBlk = blkPc.size();

    // 2. Fixed-point abstract interpretation for entry stack depths and types.
    std::vector<uint8_t> visited(nBlk, 0), locUsed((size_t)(m.maxLocals + 2) * 3, 0), stkUsed((size_t)(m.maxStack + 2) * 3, 0);
    std::vector<std::vector<JType>> entryStk(nBlk);
    std::vector<size_t> wl = {0};
    visited[0] = 1;
    auto useLoc = [&](size_t idx, JType t) {
      size_t k = idx * 3 + (size_t)irKind(toIRType(t));
      if (k >= locUsed.size())
        locUsed.resize(k + 3, 0);
      locUsed[k] = 1;
    };
    {
      size_t s = 0;
      if (!m.isStatic)
        useLoc(s++, JT_REF);
      for (JType t : m.params) {
        useLoc(s, t);
        s += isCat2(t) ? 2 : 1;
      }
    }
    auto prop = [&](size_t targetPc, const std::vector<JType>& stk) -> bool {
      int bi = pcToBlk[targetPc];
      if (bi < 0)
        return false;
      for (size_t s = 0; s < stk.size(); s++) {
        size_t k = s * 3 + (size_t)irKind(toIRType(stk[s]));
        if (k >= stkUsed.size())
          stkUsed.resize(k + 3, 0);
        stkUsed[k] = 1;
      }
      if (!visited[(size_t)bi]) {
        visited[(size_t)bi] = 1;
        entryStk[(size_t)bi] = stk;
        wl.push_back((size_t)bi);
      } else if (entryStk[(size_t)bi].size() != stk.size())
        return false;
      return true;
    };

    while (!wl.empty()) {
      size_t bi = wl.back();
      wl.pop_back();
      std::vector<JType> stk = entryStk[bi];
      size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len;
      bool term = false;
      auto popT = [&]() { JType t = stk.back(); stk.pop_back(); return t; };
      auto cpTy = [&](uint16_t idx) -> JType {
        uint8_t tg = cls.cp[idx].tag;
        return tg == CP_Float ? JT_FLOAT : tg == CP_Long ? JT_LONG
                                       : tg == CP_Double ? JT_DOUBLE
                                       : tg == CP_String ? JT_REF
                                                         : JT_INT;
      };
      while (pc < endPc && !term) {
        uint8_t op = code[pc];
        size_t nxt = pc + instrLen(code, pc);
        if (op == 0x00 || (op >= 0x74 && op <= 0x77)) {
        } else if (op == 0x01 || op == 0xbb)
          stk.push_back(JT_REF);
        else if (op >= 0x02 && op <= 0x11)
          stk.push_back(op <= 0x08 || op >= 0x10 ? JT_INT : op <= 0x0a ? JT_LONG
                                                        : op <= 0x0d   ? JT_FLOAT
                                                                       : JT_DOUBLE);
        else if (op >= 0x12 && op <= 0x14)
          stk.push_back(cpTy(op == 0x12 ? code[pc + 1] : rdU2(code, pc + 1)));
        else if (op >= 0x15 && op <= 0x2d) {
          bool w = op <= 0x19;
          JType t = (JType)(JT_INT + (w ? op - 0x15 : (op - 0x1a) / 4));
          useLoc(w ? code[pc + 1] : (size_t)((op - 0x1a) & 3), t);
          stk.push_back(t);
        } else if (op >= 0x2e && op <= 0x35) {
          popT();
          popT();
          stk.push_back(kArrElem[op - 0x2e].ty);
        } else if (op >= 0x36 && op <= 0x4e) {
          bool w = op <= 0x3a;
          popT();
          useLoc(w ? code[pc + 1] : (size_t)((op - 0x3b) & 3), (JType)(JT_INT + (w ? op - 0x36 : (op - 0x3b) / 4)));
        } else if (op >= 0x4f && op <= 0x56) {
          popT();
          popT();
          popT();
        } else if (op == 0x57)
          popT();
        else if (op == 0x58) {
          if (!isCat2(popT()))
            popT();
        } else if (op == 0x59)
          stk.push_back(stk.back());
        else if (op == 0x5a) {
          JType a = popT(), b = popT();
          stk.push_back(a);
          stk.push_back(b);
          stk.push_back(a);
        } else if (op == 0x5c) {
          if (isCat2(stk.back()))
            stk.push_back(stk.back());
          else {
            JType a = stk[stk.size() - 1], b = stk[stk.size() - 2];
            stk.push_back(b);
            stk.push_back(a);
          }
        } else if (op == 0x5f)
          std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
        else if (op >= 0x60 && op <= 0x73) {
          popT();
          popT();
          stk.push_back((JType)(JT_INT + ((op - 0x60) & 3)));
        } else if (op >= 0x78 && op <= 0x83) {
          popT();
          popT();
          stk.push_back((op & 1) ? JT_LONG : JT_INT);
        } else if (op == 0x84)
          useLoc(code[pc + 1], JT_INT);
        else if (op >= 0x85 && op <= 0x93) {
          popT();
          stk.push_back(kConvTy[op - 0x85]);
        } else if (op >= 0x94 && op <= 0x98) {
          popT();
          popT();
          stk.push_back(JT_INT);
        } else if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
          popT();
          if (op >= 0x9f && op <= 0xa6)
            popT();
          if (!prop((size_t)((intptr_t)pc + rdS2(code, pc + 1)), stk) || !prop(nxt, stk))
            return false;
          term = true;
        } else if (op == 0xa7 || op == 0xc8) {
          if (!prop((size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1))), stk))
            return false;
          term = true;
        } else if (op == 0xaa || op == 0xab) {
          popT();
          size_t p = (pc + 4) & ~(size_t)3;
          if (!prop((size_t)((intptr_t)pc + rdS4(code, p)), stk))
            return false;
          if (op == 0xaa) {
            for (int32_t i = 0, n = rdS4(code, p + 8) - rdS4(code, p + 4); i <= n; i++)
              if (!prop((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4)), stk))
                return false;
          } else {
            for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
              if (!prop((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8)), stk))
                return false;
          }
          term = true;
        } else if (op >= 0xac && op <= 0xb1) {
          if (op != 0xb1)
            popT();
          term = true;
        } else if (op == 0xb2 || op == 0xb4) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          if (op == 0xb4)
            popT();
          size_t p = 0;
          stk.push_back(parseFieldType(fd, p));
        } else if (op == 0xb3 || op == 0xb5) {
          popT();
          if (op == 0xb5)
            popT();
        } else if (op >= 0xb6 && op <= 0xb8) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size() + (op != 0xb8 ? 1 : 0); k--;)
            popT();
          if (rty != JT_VOID)
            stk.push_back(rty);
        } else if (op == 0xbc || op == 0xbe) {
          popT();
          stk.push_back(op == 0xbc ? JT_REF : JT_INT);
        } else
          return false;
        pc = nxt;
      }
      if (!term && endPc < len && !prop(endPc, stk))
        return false;
    }

    // 3. Allocate RIR blocks and uniform typed Op::Slots (SROA promotes all to SSA).
    Block* entry = f->newBlock(nullptr);
    std::vector<Block*> rirBlk(nBlk, nullptr);
    for (size_t i = 0; i < nBlk; i++)
      if (visited[i])
        rirBlk[i] = f->newBlock(nullptr);

    auto mkSlot = [&](int kind) -> Inst* {
      u32 sz = kind == 1 ? 4 : 8, idx = f->slots.n;
      f->slots.push(Slot{sz, sz});
      Inst* s = f->emitEnd(entry, Op::Slot, IT_W);
      s->imm = idx;
      return s;
    };
    std::vector<Inst*> locSlot(locUsed.size(), nullptr), stkSlot(stkUsed.size(), nullptr);
    for (size_t k = 0; k < locUsed.size(); k++)
      if (locUsed[k])
        locSlot[k] = mkSlot((int)(k % 3));
    for (size_t k = 0; k < stkUsed.size(); k++)
      if (stkUsed[k])
        stkSlot[k] = mkSlot((int)(k % 3));

    auto storeTo = [&](Block* b, Inst* slot, Inst* v) { f->emitEnd(b, Op::Store, IT_VOID, IRFunc::zeroLoc, slot, v)->size = v->ty == IT_F32 ? 4 : 8; };
    auto loadFrom = [&](Block* b, Inst* slot, u8 ty) -> Inst* {
      Inst* ld = f->emitEnd(b, Op::Load, ty, IRFunc::zeroLoc, slot);
      ld->size = ty == IT_F32 ? 4 : 8;
      return ld;
    };
    auto ext = [&](Block* b, Op op, Inst* v, i64 bits) -> Inst* {
      Inst* e = f->emitEnd(b, op, IT_W, IRFunc::zeroLoc, v);
      e->imm = bits;
      return e;
    };

    {
      u32 ai = 0;
      size_t sl = 0;
      if (!m.isStatic) {
        Inst* a = f->emitEnd(entry, Op::Arg, IT_W);
        a->imm = ai++;
        storeTo(entry, locSlot[sl++ * 3], a);
      }
      for (JType t : m.params) {
        u8 ty = toIRType(t);
        Inst* a = f->emitEnd(entry, Op::Arg, ty);
        a->imm = ai++;
        if (t == JT_INT)
          a = ext(entry, Op::SExt, a, 32);
        storeTo(entry, locSlot[sl * 3 + (size_t)irKind(ty)], a);
        sl += isCat2(t) ? 2 : 1;
      }
      irEmitBr(f, entry, rirBlk[0], IRFunc::zeroLoc);
    }

    // 4. Lower every reachable bytecode block to RIR.
    struct SVal {
      Inst* v;
      JType ty;
    };
    for (size_t bi = 0; bi < nBlk; bi++) {
      if (!visited[bi])
        continue;
      Block* cur = rirBlk[bi];
      std::vector<SVal> stk;
      for (size_t s = 0; s < entryStk[bi].size(); s++) {
        JType t = entryStk[bi][s];
        u8 ty = toIRType(t);
        stk.push_back({loadFrom(cur, stkSlot[s * 3 + (size_t)irKind(ty)], ty), t});
      }
      auto pop = [&]() { SVal v = stk.back(); stk.pop_back(); return v; };
      auto spill = [&](Block* b) {
        for (size_t s = 0; s < stk.size(); s++)
          storeTo(b, stkSlot[s * 3 + (size_t)irKind(stk[s].v->ty)], stk[s].v);
      };
      auto emitTrap = [&](int32_t kind, Inst* idx, Inst* lenV) -> Block* {
        Block* tb = f->newBlock(nullptr);
        Inst* c = f->emitEnd(tb, Op::Call, IT_VOID, IRFunc::zeroLoc, f->emitConstEnd(tb, kind, IT_W),
                             idx ? idx : f->emitConstEnd(tb, 0, IT_W), lenV ? lenV : f->emitConstEnd(tb, 0, IT_W));
        c->imm = fnThrowOob;
        f->emitEnd(tb, Op::Ret, IT_VOID)->imm = RET_NEVER;
        return tb;
      };
      auto emitNullCheck = [&](Inst* ref) {
        Inst* eq = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ref, f->emitConstEnd(cur, 0, IT_W));
        eq->ptr = true;
        Block* ok = f->newBlock(nullptr);
        irEmitCondBr(f, cur, eq, emitTrap(0, nullptr, nullptr), ok, IRFunc::zeroLoc);
        cur = ok;
      };
      auto emitElemAddr = [&](Inst* arr, Inst* idx, uint32_t shift) -> Inst* {
        emitNullCheck(arr);
        Inst* lp = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W));
        Inst* alen = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, lp);
        alen->size = 4;
        alen->sign = false;
        alen->tc = TC_RO;
        Block* ok = f->newBlock(nullptr);
        irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, IRFunc::zeroLoc, idx, alen), ok, emitTrap(1, idx, alen), IRFunc::zeroLoc);
        cur = ok;
        Inst* base = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)sizeof(JHeader), IT_W));
        Inst* disp = shift ? f->emitEnd(cur, Op::Shl, IT_W, IRFunc::zeroLoc, idx, f->emitConstEnd(cur, shift, IT_W)) : idx;
        return f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, base, disp);
      };
      auto emitFConst = [&](float fv) { uint32_t b = 0; memcpy(&b, &fv, 4); return f->emitConstEnd(cur, (i64)b, IT_F32); };
      auto emitDConst = [&](double dv) { uint64_t b = 0; memcpy(&b, &dv, 8); return f->emitConstEnd(cur, (i64)b, IT_F64); };
      auto emitLdc = [&](uint16_t idx) {
        const CpEntry& e = cls.cp[idx];
        if (e.tag == CP_Integer)
          stk.push_back({f->emitConstEnd(cur, (int32_t)e.i64, IT_W), JT_INT});
        else if (e.tag == CP_Float)
          stk.push_back({emitFConst(e.f32), JT_FLOAT});
        else if (e.tag == CP_Long)
          stk.push_back({f->emitConstEnd(cur, e.i64, IT_W), JT_LONG});
        else if (e.tag == CP_Double)
          stk.push_back({emitDConst(e.f64), JT_DOUBLE});
        else if (e.tag == CP_String)
          stk.push_back({f->emitConstEnd(cur, (intptr_t)cls.utf8((uint16_t)e.u1).c_str(), IT_W), JT_REF});
      };

      size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len;
      bool term = false;
      while (pc < endPc && !term) {
        uint8_t op = code[pc];
        size_t nxt = pc + instrLen(code, pc);
        if (op == 0x00) {
        } else if (op == 0x01) {
          stk.push_back({f->emitConstEnd(cur, 0, IT_W), JT_REF});
        } else if (op >= 0x02 && op <= 0x0f) {
          if (op <= 0x08)
            stk.push_back({f->emitConstEnd(cur, (int32_t)op - 3, IT_W), JT_INT});
          else if (op <= 0x0a)
            stk.push_back({f->emitConstEnd(cur, op - 9, IT_W), JT_LONG});
          else if (op <= 0x0d)
            stk.push_back({emitFConst((float)(op - 0x0b)), JT_FLOAT});
          else
            stk.push_back({emitDConst((double)(op - 0x0e)), JT_DOUBLE});
        } else if (op == 0x10 || op == 0x11) {
          stk.push_back({f->emitConstEnd(cur, op == 0x10 ? (int8_t)code[pc + 1] : rdS2(code, pc + 1), IT_W), JT_INT});
        } else if (op >= 0x12 && op <= 0x14) {
          emitLdc(op == 0x12 ? code[pc + 1] : rdU2(code, pc + 1));
        } else if (op >= 0x15 && op <= 0x2d) {
          bool w = op <= 0x19;
          JType t = (JType)(JT_INT + (w ? op - 0x15 : (op - 0x1a) / 4));
          size_t idx = w ? code[pc + 1] : (size_t)((op - 0x1a) & 3);
          u8 ty = toIRType(t);
          stk.push_back({loadFrom(cur, locSlot[idx * 3 + (size_t)irKind(ty)], ty), t});
        } else if (op >= 0x36 && op <= 0x4e) {
          size_t idx = op <= 0x3a ? code[pc + 1] : (size_t)((op - 0x3b) & 3);
          SVal v = pop();
          storeTo(cur, locSlot[idx * 3 + (size_t)irKind(v.v->ty)], v.v);
        } else if (op >= 0x2e && op <= 0x35) {
          const ElemDesc& e = kArrElem[op - 0x2e];
          Inst *idx = pop().v, *arr = pop().v, *addr = emitElemAddr(arr, idx, e.shift);
          u8 rty = toIRType(e.ty);
          Inst* ld = f->emitEnd(cur, Op::Load, rty, IRFunc::zeroLoc, addr);
          ld->size = (u8)(1u << e.shift);
          ld->sign = e.sign;
          ld->tc = e.shift == 0 ? (u8)TC_ANY : isFloatTy(rty) ? (u8)(TC_FLOAT + e.shift)
                                                              : (u8)(TC_INT + e.shift);
          stk.push_back({ld, e.ty});
        } else if (op >= 0x4f && op <= 0x56) {
          const ElemDesc& e = kArrElem[op - 0x4f];
          SVal val = pop();
          Inst *idx = pop().v, *arr = pop().v, *addr = emitElemAddr(arr, idx, e.shift);
          Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, val.v);
          st->size = (u8)(1u << e.shift);
          st->tc = e.shift == 0 ? (u8)TC_ANY : isFloatTy(val.v->ty) ? (u8)(TC_FLOAT + e.shift)
                                                                    : (u8)(TC_INT + e.shift);
        } else if (op == 0x57) {
          pop();
        } else if (op == 0x58) {
          if (!isCat2(pop().ty))
            pop();
        } else if (op == 0x59) {
          stk.push_back(stk.back());
        } else if (op == 0x5a) {
          SVal a = pop(), b = pop();
          stk.push_back(a);
          stk.push_back(b);
          stk.push_back(a);
        } else if (op == 0x5c) {
          if (isCat2(stk.back().ty))
            stk.push_back(stk.back());
          else {
            SVal a = stk[stk.size() - 1], b = stk[stk.size() - 2];
            stk.push_back(b);
            stk.push_back(a);
          }
        } else if (op == 0x5f) {
          std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
        } else if (op >= 0x60 && op <= 0x71) {
          static constexpr Op kIntOps[5] = {Op::Add, Op::Sub, Op::Mul, Op::DivS, Op::RemS};
          static constexpr Op kFltOps[4] = {Op::FAdd, Op::FSub, Op::FMul, Op::FDiv};
          int k = (op - 0x60) >> 2, sub = (op - 0x60) & 3;
          Inst *b = pop().v, *a = pop().v;
          if (sub >= 2)
            stk.push_back({f->emitEnd(cur, kFltOps[k], sub == 2 ? IT_F32 : IT_F64, IRFunc::zeroLoc, a, b), sub == 2 ? JT_FLOAT : JT_DOUBLE});
          else {
            if (k >= 3) {
              Block* ok = f->newBlock(nullptr);
              irEmitCondBr(f, cur, f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, 0, IT_W)),
                           emitTrap(2, nullptr, nullptr), ok, IRFunc::zeroLoc);
              cur = ok;
            }
            Inst* r = f->emitEnd(cur, kIntOps[k], IT_W, IRFunc::zeroLoc, a, b);
            stk.push_back({sub == 0 ? ext(cur, Op::SExt, r, 32) : r, sub == 0 ? JT_INT : JT_LONG});
          }
        } else if (op >= 0x74 && op <= 0x77) {
          Inst* a = pop().v;
          if (op == 0x74)
            stk.push_back({ext(cur, Op::SExt, f->emitEnd(cur, Op::Neg, IT_W, IRFunc::zeroLoc, a), 32), JT_INT});
          else if (op == 0x75)
            stk.push_back({f->emitEnd(cur, Op::Neg, IT_W, IRFunc::zeroLoc, a), JT_LONG});
          else
            stk.push_back({f->emitEnd(cur, Op::FNeg, op == 0x76 ? IT_F32 : IT_F64, IRFunc::zeroLoc, a), op == 0x76 ? JT_FLOAT : JT_DOUBLE});
        } else if (op >= 0x78 && op <= 0x83) {
          Inst *b = pop().v, *a = pop().v;
          bool isL = (op & 1) != 0;
          Op iop = op <= 0x79 ? Op::Shl : op <= 0x7b ? Op::ShrA
                                      : op <= 0x7d   ? Op::ShrL
                                      : op <= 0x7f   ? Op::And
                                      : op <= 0x81   ? Op::Or
                                                     : Op::Xor;
          if (op <= 0x7d) {
            b = f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, isL ? 63 : 31, IT_W));
            if (op == 0x7c)
              a = ext(cur, Op::ZExt, a, 32);
          }
          Inst* r = f->emitEnd(cur, iop, IT_W, IRFunc::zeroLoc, a, b);
          stk.push_back({isL ? r : ext(cur, Op::SExt, r, 32), isL ? JT_LONG : JT_INT});
        } else if (op == 0x84) {
          size_t idx = code[pc + 1];
          Inst* v = loadFrom(cur, locSlot[idx * 3], IT_W);
          storeTo(cur, locSlot[idx * 3], ext(cur, Op::SExt, f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, (int8_t)code[pc + 2], IT_W)), 32));
        } else if (op >= 0x85 && op <= 0x93) {
          Inst* a = pop().v;
          JType dt = kConvTy[op - 0x85];
          Inst* r = a;
          if (op == 0x86 || op == 0x87 || op == 0x89 || op == 0x8a) {
            r = f->emitEnd(cur, Op::IToF, toIRType(dt), IRFunc::zeroLoc, a);
            r->sign = true;
          } else if (op == 0x8b || op == 0x8c || op == 0x8e || op == 0x8f) {
            r = f->emitEnd(cur, Op::FToI, IT_W, IRFunc::zeroLoc, a);
            r->sign = true;
            r->size = dt == JT_INT ? 4 : 8;
            if (dt == JT_INT)
              r = ext(cur, Op::SExt, r, 32);
          } else if (op == 0x8d || op == 0x90)
            r = f->emitEnd(cur, Op::FConv, toIRType(dt), IRFunc::zeroLoc, a);
          else if (op == 0x88)
            r = ext(cur, Op::SExt, a, 32);
          else if (op == 0x91)
            r = ext(cur, Op::SExt, a, 8);
          else if (op == 0x92)
            r = ext(cur, Op::ZExt, a, 16);
          else if (op == 0x93)
            r = ext(cur, Op::SExt, a, 16);
          stk.push_back({r, dt});
        } else if (op >= 0x94 && op <= 0x98) {
          Inst *b = pop().v, *a = pop().v;
          if (op == 0x94) {
            Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, b, a), f->emitConstEnd(cur, 1, IT_W), f->emitConstEnd(cur, 0, IT_W));
            stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, a, b), f->emitConstEnd(cur, -1, IT_W), s1), JT_INT});
          } else {
            bool isG = (op == 0x96 || op == 0x98);
            Inst* ord = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, isG ? a : b, isG ? b : a);
            Inst* eq = f->emitEnd(cur, Op::FEq, IT_W, IRFunc::zeroLoc, a, b);
            Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, eq, f->emitConstEnd(cur, 0, IT_W), f->emitConstEnd(cur, isG ? 1 : -1, IT_W));
            stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, ord, f->emitConstEnd(cur, isG ? -1 : 1, IT_W), s1), JT_INT});
          }
        } else if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
          Inst *b = (op >= 0x9f && op <= 0xa6) ? pop().v : f->emitConstEnd(cur, 0, IT_W), *a = pop().v;
          int k = op == 0xc6 ? 0 : op == 0xc7 ? 1
                               : op <= 0x9e   ? op - 0x99
                               : op <= 0xa4   ? op - 0x9f
                                              : op - 0xa5;
          Inst* cond = k == 0   ? f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, a, b)
                       : k == 1 ? f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, a, b)
                       : k == 2 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, a, b)
                       : k == 3 ? f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, b, a)
                       : k == 4 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, b, a)
                                : f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, a, b);
          spill(cur);
          Block *tb = rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS2(code, pc + 1))]], *fb = rirBlk[(size_t)pcToBlk[nxt]];
          if (tb == fb)
            irEmitBr(f, cur, tb, IRFunc::zeroLoc);
          else
            irEmitCondBr(f, cur, cond, tb, fb, IRFunc::zeroLoc);
          term = true;
        } else if (op == 0xa7 || op == 0xc8) {
          spill(cur);
          irEmitBr(f, cur, rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1)))]], IRFunc::zeroLoc);
          term = true;
        } else if (op == 0xaa || op == 0xab) {
          Inst* key = pop().v;
          spill(cur);
          size_t p = (pc + 4) & ~(size_t)3;
          Block* defBlk = rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p))]];
          std::vector<std::pair<int32_t, Block*>> cases;
          if (op == 0xaa) {
            int32_t lo = rdS4(code, p + 4), hi = rdS4(code, p + 8);
            for (int32_t i = 0; i <= hi - lo; i++)
              cases.push_back({lo + i, rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4))]]});
          } else {
            for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
              cases.push_back({rdS4(code, p + 8 + (size_t)i * 8), rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8))]]});
          }
          std::vector<Inst*> ks;
          for (auto& kv : cases)
            ks.push_back(f->emitConstEnd(cur, kv.first, IT_W));
          Inst* sw = f->emitEnd(cur, Op::Switch, IT_VOID, IRFunc::zeroLoc, key);
          irAddEdge(cur, defBlk);
          for (size_t i = 0; i < cases.size(); i++) {
            addArg(sw, ks[i]);
            irAddEdge(cur, cases[i].second);
          }
          term = true;
        } else if (op >= 0xac && op <= 0xb1) {
          if (op == 0xb1)
            f->emitEnd(cur, Op::Ret, IT_VOID);
          else
            f->emitEnd(cur, Op::Ret, IT_VOID, IRFunc::zeroLoc, pop().v);
          term = true;
        } else if (op == 0xb2 || op == 0xb3) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          if (op == 0xb2 && cn == "java/lang/System" && fn == "out")
            stk.push_back({f->emitConstEnd(cur, 1, IT_W), JT_REF});
          else {
            JClass* tc = rt.findClass(cn);
            JField* jf = rt.findField(tc, fn);
            if (!tc || !jf)
              return false;
            Inst* addr = f->emitConstEnd(cur, (intptr_t)&tc->statics[jf->offset], IT_W);
            u8 ty = toIRType(jf->ty), sz = ty == IT_F32 ? 4 : 8;
            if (op == 0xb2) {
              Inst* ld = f->emitEnd(cur, Op::Load, ty, IRFunc::zeroLoc, addr);
              ld->size = sz;
              stk.push_back({jf->ty == JT_INT ? ext(cur, Op::SExt, ld, 32) : ld, jf->ty});
            } else
              f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, pop().v)->size = sz;
          }
        } else if (op == 0xb4 || op == 0xb5) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          JClass* tc = rt.findClass(cn);
          JField* jf = rt.findField(tc, fn);
          if (!tc || !jf)
            return false;
          u8 ty = toIRType(jf->ty), sh = jf->size == 1 ? 0 : jf->size == 2 ? 1
                                                         : jf->size == 4   ? 2
                                                                           : 3;
          u8 tcCls = sh == 0 ? (u8)TC_ANY : isFloatTy(ty) ? (u8)(TC_FLOAT + sh)
                                                          : (u8)(TC_INT + sh);
          Inst *val = op == 0xb5 ? pop().v : nullptr, *obj = pop().v;
          emitNullCheck(obj);
          Inst* addr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, obj, f->emitConstEnd(cur, jf->offset, IT_W));
          if (op == 0xb4) {
            Inst* ld = f->emitEnd(cur, Op::Load, ty, IRFunc::zeroLoc, addr);
            ld->size = jf->size;
            ld->sign = jf->isSigned;
            ld->tc = tcCls;
            stk.push_back({ld, jf->ty});
          } else {
            Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, val);
            st->size = jf->size;
            st->tc = tcCls;
          }
        } else if (op >= 0xb6 && op <= 0xb8) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          std::vector<Inst*> ca(pty.size() + (op != 0xb8 ? 1 : 0));
          for (size_t k = ca.size(); k--;)
            ca[k] = pop().v;
          if (cn == "java/lang/Object" && mn == "<init>") {
          } else if (cn == "java/io/PrintStream" && mn == "println") {
            uint32_t fi = pty.empty() ? fnPrV : pty[0] == JT_INT  ? fnPrI
                                            : pty[0] == JT_LONG   ? fnPrL
                                            : pty[0] == JT_FLOAT  ? fnPrF
                                            : pty[0] == JT_DOUBLE ? fnPrD
                                                                  : fnPrS;
            Inst* c = pty.empty() ? f->emitEnd(cur, Op::Call, IT_VOID) : f->emitEnd(cur, Op::Call, IT_VOID, IRFunc::zeroLoc, ca[1]);
            c->imm = fi;
          } else {
            JClass* tc = rt.findClass(cn);
            JMethod* tm = rt.findMethod(tc, mn, md);
            if (!tc || !tm || tm->irFuncIdx == ~0u)
              return false;
            Inst* c = f->emitEnd(cur, Op::Call, toIRType(rty));
            c->imm = tm->irFuncIdx;
            for (Inst* a : ca)
              addArg(c, a);
            if (rty != JT_VOID)
              stk.push_back({rty == JT_INT ? ext(cur, Op::SExt, c, 32) : c, rty});
          }
        } else if (op == 0xbb) {
          JClass* tc = rt.findClass(cls.className(rdU2(code, pc + 1)));
          if (!tc)
            return false;
          Inst* c = f->emitEnd(cur, Op::Call, IT_W, IRFunc::zeroLoc, f->emitConstEnd(cur, (intptr_t)tc, IT_W));
          c->imm = fnNewObj;
          stk.push_back({c, JT_REF});
        } else if (op == 0xbc) {
          Inst* c = f->emitEnd(cur, Op::Call, IT_W, IRFunc::zeroLoc, f->emitConstEnd(cur, code[pc + 1], IT_W), pop().v);
          c->imm = fnNewArray;
          stk.push_back({c, JT_REF});
        } else if (op == 0xbe) {
          Inst* arr = pop().v;
          emitNullCheck(arr);
          Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
          ld->size = 4;
          ld->sign = true;
          ld->tc = TC_RO;
          stk.push_back({ld, JT_INT});
        } else
          return false;
        pc = nxt;
      }
      if (!term && endPc < len) {
        spill(cur);
        irEmitBr(f, cur, rirBlk[(size_t)pcToBlk[endPc]], IRFunc::zeroLoc);
      }
    }
    return true;
  }

  bool compile(JvmRuntime& rt, bool verifyIr, bool dumpIr) {
    const char* host = hostTarget();
    Target* T = host ? targetByName(host) : nullptr;
    if (!T)
      return fprintf(stderr, "jvm: host target not supported for JIT\n"), false;
    enableHostExts(*T, true);
    M.wordBits = T->wordBits();
    M.ptrBits = T->ptrBits();
    M.bigEndian = T->bigEndian;
    M.cc = T->cc;

    fnNewArray = addIRFunc("jvm_newarray", IT_W, {IT_W, IT_W}, false)->index;
    fnNewObj = addIRFunc("jvm_newobj", IT_W, {IT_W}, false)->index;
    fnThrowOob = addIRFunc("jvm_throw_oob", IT_VOID, {IT_W, IT_W, IT_W}, false)->index;
    fnPrI = addIRFunc("jvm_println_i", IT_VOID, {IT_W}, false)->index;
    fnPrL = addIRFunc("jvm_println_l", IT_VOID, {IT_W}, false)->index;
    fnPrF = addIRFunc("jvm_println_f", IT_VOID, {IT_F32}, false)->index;
    fnPrD = addIRFunc("jvm_println_d", IT_VOID, {IT_F64}, false)->index;
    fnPrS = addIRFunc("jvm_println_s", IT_VOID, {IT_W}, false)->index;
    fnPrV = addIRFunc("jvm_println_v", IT_VOID, {}, false)->index;

    for (auto& c : rt.classes) {
      for (auto& m : c->methods) {
        if (m.code.empty())
          continue;
        m.symName = c->name + "$" + m.name + "$" + m.desc;
        IRFunc* f = M.A.make<IRFunc>();
        f->name = strtab.intern(m.symName.c_str());
        f->index = M.funcs.n;
        f->retTy = toIRType(m.ret);
        f->retVal = f->retTy != IT_VOID;
        f->exported = true;
        if (!m.isStatic)
          f->paramTy.push(IT_W);
        for (JType p : m.params)
          f->paramTy.push(toIRType(p));
        f->nparams = f->paramTy.n;
        m.irFuncIdx = f->index;
        M.funcs.push(f);
      }
    }
    for (auto& c : rt.classes)
      for (auto& m : c->methods)
        if (m.irFuncIdx != ~0u && !lowerMethod(rt, *c, m, M.funcs[m.irFuncIdx]))
          return fprintf(stderr, "jvm: JIT lowering failed for %s.%s%s\n", c->name.c_str(), m.name.c_str(), m.desc.c_str()), false;

    Vec<JitSym> syms;
    syms.push(JitSym{"jvm_newarray", (void*)&jvmNewArray});
    syms.push(JitSym{"jvm_newobj", (void*)&jvmNewObj});
    syms.push(JitSym{"jvm_throw_oob", (void*)&jvmThrowOob});
    syms.push(JitSym{"jvm_println_i", (void*)&jvmPrintlnI});
    syms.push(JitSym{"jvm_println_l", (void*)&jvmPrintlnL});
    syms.push(JitSym{"jvm_println_f", (void*)&jvmPrintlnF});
    syms.push(JitSym{"jvm_println_d", (void*)&jvmPrintlnD});
    syms.push(JitSym{"jvm_println_s", (void*)&jvmPrintlnS});
    syms.push(JitSym{"jvm_println_v", (void*)&jvmPrintlnV});

    CompileOptions opt;
    opt.optLevel = 2;
    opt.verifyIr = verifyIr;
    opt.dumpIr = dumpIr;
    StrBuf err;
    if (!jitCompileIR(M, *T, opt, img, obj, &err, &syms))
      return fprintf(stderr, "jvm: jitCompileIR failed: %s\n", err.c_str()), false;
    for (auto& c : rt.classes)
      for (auto& m : c->methods)
        if (m.irFuncIdx != ~0u)
          m.jitFn = img.lookup(obj, m.symName.c_str());
    return true;
  }
};

// --- Compact standard .class binary builder for built-in self-tests ---

struct ByteBuf {
  std::vector<uint8_t> b;
  void u1(uint8_t v) { b.push_back(v); }
  void u2(uint16_t v) {
    u1((uint8_t)(v >> 8));
    u1((uint8_t)v);
  }
  void u4(uint32_t v) {
    u2((uint16_t)(v >> 16));
    u2((uint16_t)v);
  }
  void u8(uint64_t v) {
    u4((uint32_t)(v >> 32));
    u4((uint32_t)v);
  }
  void put(std::initializer_list<uint8_t> xs) { b.insert(b.end(), xs); }
  void op2(uint8_t op, uint16_t idx) {
    u1(op);
    u2(idx);
  }
  void patchI2(size_t at, int16_t v) {
    b[at] = (uint8_t)((uint16_t)v >> 8);
    b[at + 1] = (uint8_t)v;
  }
  void patchI4(size_t at, int32_t v) {
    b[at] = (uint8_t)((uint32_t)v >> 24);
    b[at + 1] = (uint8_t)((uint32_t)v >> 16);
    b[at + 2] = (uint8_t)((uint32_t)v >> 8);
    b[at + 3] = (uint8_t)v;
  }
  size_t br(uint8_t op) {
    size_t pc = b.size();
    u1(op);
    u2(0);
    return pc;
  }
  void patchBr(size_t brPc, size_t tgt) { patchI2(brPc + 1, (int16_t)((intptr_t)tgt - (intptr_t)brPc)); }
};

struct ClassWriter {
  struct RawCp {
    uint8_t tag;
    uint16_t a = 0, b = 0;
    uint64_t v = 0;
    std::string s;
  };
  struct RawF {
    uint16_t fl, n, d;
  };
  struct RawM {
    uint16_t fl, n, d, ms, ml;
    std::vector<uint8_t> code;
  };
  std::vector<RawCp> cp;
  uint16_t thisCls, superCls, codeName;
  std::vector<RawF> fields;
  std::vector<RawM> methods;

  ClassWriter(const std::string& nm, const std::string& sup = "java/lang/Object") {
    thisCls = addClass(nm);
    superCls = addClass(sup);
    codeName = addUtf8("Code");
  }
  uint16_t addUtf8(const std::string& s) {
    for (size_t i = 0; i < cp.size(); i++)
      if (cp[i].tag == CP_Utf8 && cp[i].s == s)
        return (uint16_t)(i + 1);
    cp.push_back({CP_Utf8, 0, 0, 0, s});
    return (uint16_t)cp.size();
  }
  uint16_t addClass(const std::string& s) {
    uint16_t u = addUtf8(s);
    cp.push_back({CP_Class, u, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addMember(uint8_t tg, const std::string& c, const std::string& n, const std::string& d) {
    uint16_t ci = addClass(c), nu = addUtf8(n), du = addUtf8(d);
    cp.push_back({CP_NameAndType, nu, du, 0, ""});
    uint16_t nt = (uint16_t)cp.size();
    cp.push_back({tg, ci, nt, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addDouble(double d) {
    uint64_t bits = 0;
    memcpy(&bits, &d, 8);
    cp.push_back({CP_Double, 0, 0, bits, ""});
    uint16_t idx = (uint16_t)cp.size();
    cp.push_back({0, 0, 0, 0, ""});
    return idx;
  }
  void addField(uint16_t fl, const std::string& n, const std::string& d) { fields.push_back({fl, addUtf8(n), addUtf8(d)}); }
  void addMethod(uint16_t fl, const std::string& n, const std::string& d, uint16_t ms, uint16_t ml, std::vector<uint8_t> c) {
    methods.push_back({fl, addUtf8(n), addUtf8(d), ms, ml, std::move(c)});
  }
  std::vector<uint8_t> finish() const {
    ByteBuf o;
    o.u4(0xCAFEBABEu);
    o.u2(0);
    o.u2(52);
    o.u2((uint16_t)(cp.size() + 1));
    for (const RawCp& e : cp) {
      if (!e.tag)
        continue;
      o.u1(e.tag);
      if (e.tag == CP_Utf8) {
        o.u2((uint16_t)e.s.size());
        for (char ch : e.s)
          o.u1((uint8_t)ch);
      } else if (e.tag == CP_Class || e.tag == CP_String)
        o.u2(e.a);
      else if (e.tag == CP_Double || e.tag == CP_Long)
        o.u8(e.v);
      else {
        o.u2(e.a);
        o.u2(e.b);
      }
    }
    o.u2(0x0021);
    o.u2(thisCls);
    o.u2(superCls);
    o.u2(0);
    o.u2((uint16_t)fields.size());
    for (const RawF& f : fields) {
      o.u2(f.fl);
      o.u2(f.n);
      o.u2(f.d);
      o.u2(0);
    }
    o.u2((uint16_t)methods.size());
    for (const RawM& m : methods) {
      o.u2(m.fl);
      o.u2(m.n);
      o.u2(m.d);
      o.u2(1);
      o.u2(codeName);
      o.u4((uint32_t)(12 + m.code.size()));
      o.u2(m.ms);
      o.u2(m.ml);
      o.u4((uint32_t)m.code.size());
      for (uint8_t x : m.code)
        o.u1(x);
      o.u2(0);
      o.u2(0);
    }
    o.u2(0);
    return o.b;
  }
};

static std::vector<uint8_t> buildPointClass() {
  ClassWriter w("Point");
  w.addField(0x0001, "x", "I");
  w.addField(0x0001, "y", "I");
  uint16_t fx = w.addMember(CP_Fieldref, "Point", "x", "I"), fy = w.addMember(CP_Fieldref, "Point", "y", "I");
  uint16_t oi = w.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
  {
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb7, oi);
    c.put({0x2a, 0x1b});
    c.op2(0xb5, fx);
    c.put({0x2a, 0x1c});
    c.op2(0xb5, fy);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(II)V", 2, 3, std::move(c.b));
  }
  {
    ByteBuf c;
    c.put({0x1b, 0x06, 0x7e});  // dir & 3
    size_t swPc = c.b.size();
    c.u1(0xaa);
    while (c.b.size() & 3)
      c.u1(0);
    size_t defAt = c.b.size();
    c.u4(0);
    c.u4(0);
    c.u4(3);
    size_t t[4];
    for (int i = 0; i < 4; i++) {
      t[i] = c.b.size();
      c.u4(0);
    }
    auto emitD = [&](uint16_t fld, uint8_t op, uint8_t k) {
      size_t p = c.b.size();
      c.put({0x2a, 0x59});
      c.op2(0xb4, fld);
      c.put({k, op});
      c.op2(0xb5, fld);
      c.u1(0xb1);
      return p;
    };
    size_t cs[4] = {emitD(fx, 0x60, 0x06), emitD(fy, 0x60, 0x08), emitD(fx, 0x64, 0x04), emitD(fy, 0x64, 0x05)};
    size_t cDef = c.b.size();
    c.u1(0xb1);
    c.patchI4(defAt, (int32_t)(cDef - swPc));
    for (int i = 0; i < 4; i++)
      c.patchI4(t[i], (int32_t)(cs[i] - swPc));
    w.addMethod(0x0001, "step", "(I)V", 3, 2, std::move(c.b));
  }
  return w.finish();
}

static std::vector<uint8_t> buildBenchClass() {
  ClassWriter w("Bench");
  uint16_t fibRef = w.addMember(CP_Methodref, "Bench", "fib", "(I)I");
  uint16_t ptCls = w.addClass("Point");
  uint16_t ptInit = w.addMember(CP_Methodref, "Point", "<init>", "(II)V");
  uint16_t ptStep = w.addMember(CP_Methodref, "Point", "step", "(I)V");
  uint16_t ptX = w.addMember(CP_Fieldref, "Point", "x", "I"), ptY = w.addMember(CP_Fieldref, "Point", "y", "I");
  uint16_t halfConst = w.addDouble(0.5);

  {  // (a) fib(int n)
    ByteBuf c;
    c.put({0x1a, 0x05});
    size_t br = c.br(0xa2);
    c.put({0x1a, 0xac});
    c.patchBr(br, c.b.size());
    c.put({0x1a, 0x04, 0x64});
    c.op2(0xb8, fibRef);
    c.put({0x1a, 0x05, 0x64});
    c.op2(0xb8, fibRef);
    c.put({0x60, 0xac});
    w.addMethod(0x0009, "fib", "(I)I", 4, 1, std::move(c.b));
  }
  {  // (b) sieve(int n)
    ByteBuf c;
    c.put({0x1a, 0x04, 0x60, 0xbc, 8, 0x4c, 0x05, 0x3d});
    size_t l1 = c.b.size();
    c.put({0x1c, 0x1c, 0x68, 0x1a});
    size_t br1 = c.br(0xa3);
    c.put({0x2b, 0x1c, 0x33});
    size_t brS = c.br(0x9a);
    c.put({0x1c, 0x1c, 0x68, 0x3e});
    size_t l2 = c.b.size();
    c.put({0x1d, 0x1a});
    size_t br2 = c.br(0xa3);
    c.put({0x2b, 0x1d, 0x04, 0x54, 0x1d, 0x1c, 0x60, 0x3e});
    c.patchBr(c.br(0xa7), l2);
    c.patchBr(br2, c.b.size());
    c.patchBr(brS, c.b.size());
    c.put({0x84, 2, 1});
    c.patchBr(c.br(0xa7), l1);
    c.patchBr(br1, c.b.size());
    c.put({0x03, 0x36, 4, 0x05, 0x3d});
    size_t l3 = c.b.size();
    c.put({0x1c, 0x1a});
    size_t br3 = c.br(0xa3);
    c.put({0x2b, 0x1c, 0x33});
    size_t brC = c.br(0x9a);
    c.put({0x84, 4, 1});
    c.patchBr(brC, c.b.size());
    c.put({0x84, 2, 1});
    c.patchBr(c.br(0xa7), l3);
    c.patchBr(br3, c.b.size());
    c.put({0x15, 4, 0xac});
    w.addMethod(0x0009, "sieve", "(I)I", 4, 5, std::move(c.b));
  }
  {  // (c) dot(double[] a, double[] b, int n)
    ByteBuf c;
    c.put({0x0e, 0x4a, 0x03, 0x36, 5});
    size_t lp = c.b.size();
    c.put({0x15, 5, 0x1c});
    size_t br = c.br(0xa2);
    c.put({0x29, 0x2a, 0x15, 5, 0x31, 0x2b, 0x15, 5, 0x31, 0x6b, 0x63, 0x4a, 0x84, 5, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.put({0x29, 0xaf});
    w.addMethod(0x0009, "dot", "([D[DI)D", 6, 6, std::move(c.b));
  }
  {  // (d) walk(int n): Point getfield/putfield + tableswitch loop
    ByteBuf c;
    c.op2(0xbb, ptCls);
    c.put({0x59, 0x04, 0x05});
    c.op2(0xb7, ptInit);
    c.put({0x4c, 0x03, 0x3d});
    size_t lp = c.b.size();
    c.put({0x1c, 0x1a});
    size_t br = c.br(0xa2);
    c.put({0x2b, 0x1c});
    c.op2(0xb6, ptStep);
    c.put({0x84, 2, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.u1(0x2b);
    c.op2(0xb4, ptX);
    c.put({0x10, 31, 0x68, 0x2b});
    c.op2(0xb4, ptY);
    c.put({0x60, 0xac});
    w.addMethod(0x0009, "walk", "(I)I", 4, 3, std::move(c.b));
  }
  {  // (e) arithTest(int x)
    ByteBuf c;
    c.put({0x1a, 0x85, 0x1a, 0x85, 0x69, 0x0a, 0x61, 0x8a});
    c.op2(0x14, halfConst);
    c.put({0x6b, 0x8e, 0x1a, 0x05, 0x7c, 0x82, 0x10, 7, 0x70, 0xac});
    w.addMethod(0x0009, "arithTest", "(I)I", 6, 1, std::move(c.b));
  }
  return w.finish();
}

static double nowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int runSelfTest(bool bench, bool verifyIr, bool dumpIr) {
  JvmRuntime rt;
  auto ptBytes = buildPointClass(), benchBytes = buildBenchClass();
  if (!rt.loadBytes(ptBytes.data(), ptBytes.size()) || !rt.loadBytes(benchBytes.data(), benchBytes.size()))
    return fprintf(stderr, "jvm: failed to parse generated .class images\n"), 1;
  JClass* bc = rt.findClass("Bench");
  JMethod *mFib = rt.findMethod(bc, "fib", "(I)I"), *mSieve = rt.findMethod(bc, "sieve", "(I)I"),
          *mDot = rt.findMethod(bc, "dot", "([D[DI)D"), *mWalk = rt.findMethod(bc, "walk", "(I)I"),
          *mArith = rt.findMethod(bc, "arithTest", "(I)I");

  double t0 = nowMs();
  JvmJit jit;
  if (!jit.compile(rt, verifyIr, dumpIr))
    return 1;
  double compileMs = nowMs() - t0;

  auto jitArith = (intptr_t (*)(intptr_t))mArith->jitFn;
  for (int x : {-1000, -7, 0, 13, 12345}) {
    int32_t iv = interpret(rt, *bc, *mArith, {JVal::ofInt(x)}).i(), jv = (int32_t)jitArith(x);
    if (iv != jv)
      return fprintf(stderr, "FAIL arithTest(%d): interp=%d jit=%d\n", x, iv, jv), 1;
  }

  const int dotN = 65536;
  void *arrA = jvmNewArray(7, dotN), *arrB = jvmNewArray(7, dotN);
  double *da = (double*)((JHeader*)arrA + 1), *db = (double*)((JHeader*)arrB + 1);
  for (int i = 0; i < dotN; i++) {
    da[i] = (double)((i & 7) - 3) * 0.25;
    db[i] = (double)(((i * 3) & 7) - 2) * 0.5;
  }

  printf("rivr JVM PoC (.class loader + interpreter + RIR JIT; compile=%.2f ms, verify-ir=%s)\n", compileMs, verifyIr ? "on" : "off");
  printf("%-24s %14s %11s %11s %10s\n", "Benchmark", "Result", "Interp(ms)", "JIT(ms)", "Speedup");
  printf("--------------------------------------------------------------------------\n");

  auto runI = [&](const char* label, JMethod* m, int n, int reps, int32_t expect) -> bool {
    double ti0 = nowMs();
    int32_t iv = interpret(rt, *bc, *m, {JVal::ofInt(n)}).i();
    double ti = nowMs() - ti0;
    auto fn = (intptr_t (*)(intptr_t))m->jitFn;
    int32_t jv = 0;
    double tj0 = nowMs();
    for (int r = 0; r < reps; r++)
      jv = (int32_t)fn(n);
    double tj = (nowMs() - tj0) / reps;
    if (iv != jv || (expect >= 0 && iv != expect))
      return fprintf(stderr, "FAIL %s: interp=%d jit=%d\n", label, iv, jv), false;
    printf("%-24s %14d %11.3f %11.3f %9.1fx\n", label, jv, ti, tj, ti / (tj > 1e-6 ? tj : 1e-6));
    return true;
  };
  if (!runI("fib(30)", mFib, 30, bench ? 20 : 1, 832040))
    return 1;
  if (!runI("sieve(100000)", mSieve, 100000, bench ? 50 : 1, 9592))
    return 1;
  {
    double ti0 = nowMs();
    double iv = interpret(rt, *bc, *mDot, {JVal::ofRef(arrA), JVal::ofRef(arrB), JVal::ofInt(dotN)}).d();
    double ti = nowMs() - ti0;
    auto fn = (double (*)(void*, void*, intptr_t))mDot->jitFn;
    int reps = bench ? 500 : 1;
    double jv = 0, tj0 = nowMs();
    for (int r = 0; r < reps; r++)
      jv = fn(arrA, arrB, dotN);
    double tj = (nowMs() - tj0) / reps;
    if (iv != jv)
      return fprintf(stderr, "FAIL dot(65536): interp=%.17g jit=%.17g\n", iv, jv), 1;
    printf("%-24s %14.3f %11.3f %11.3f %9.1fx\n", "dot(double[65536])", jv, ti, tj, ti / (tj > 1e-6 ? tj : 1e-6));
  }
  if (!runI("Point.walk(200000)", mWalk, 200000, bench ? 50 : 1, -1))
    return 1;

  printf("ALL TESTS PASSED (interpreter == RIR JIT)\n");
  jvmHeapFree();
  return 0;
}

static int runClassFile(const char* path, const char* methodName, const std::vector<int32_t>& intArgs,
                        bool useJit, bool verifyIr, bool dumpIr) {
  JvmRuntime rt;
  JClass* cls = rt.loadFile(path);
  if (!cls)
    return fprintf(stderr, "jvm: failed to load %s\n", path), 1;
  JMethod* m = methodName ? rt.findMethod(cls, methodName, "") : rt.findMethod(cls, "main", "([Ljava/lang/String;)V");
  if (!m)
    for (auto& cand : cls->methods)
      if (cand.isStatic && !cand.code.empty()) {
        m = &cand;
        break;
      }
  if (!m)
    return fprintf(stderr, "jvm: method not found in %s\n", path), 1;

  std::vector<JVal> args;
  for (size_t i = 0; i < m->params.size(); i++) {
    int32_t v = i < intArgs.size() ? intArgs[i] : 0;
    JType t = m->params[i];
    args.push_back(t == JT_INT ? JVal::ofInt(v) : t == JT_LONG ? JVal::ofLong(v)
                                              : t == JT_FLOAT  ? JVal::ofFloat((float)v)
                                              : t == JT_DOUBLE ? JVal::ofDouble((double)v)
                                                               : JVal::ofRef(nullptr));
  }
  if (!useJit) {
    JVal r = interpret(rt, *cls, *m, args);
    if (m->ret == JT_INT)
      printf("%d\n", r.i());
    else if (m->ret == JT_LONG)
      printf("%lld\n", (long long)r.l());
    else if (m->ret == JT_FLOAT)
      printf("%g\n", (double)r.f());
    else if (m->ret == JT_DOUBLE)
      printf("%.15g\n", r.d());
    return jvmHeapFree(), 0;
  }
  JvmJit jit;
  if (!jit.compile(rt, verifyIr, dumpIr) || !m->jitFn)
    return 1;
  intptr_t a[4] = {};
  for (size_t i = 0; i < args.size() && i < 4; i++)
    a[i] = (intptr_t)args[i].u;
  if (m->ret == JT_VOID)
    ((void (*)(intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3]);
  else if (m->ret == JT_DOUBLE)
    printf("%.15g\n", ((double (*)(intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3]));
  else if (m->ret == JT_FLOAT)
    printf("%g\n", (double)((float (*)(intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3]));
  else {
    intptr_t r = ((intptr_t (*)(intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3]);
    if (m->ret == JT_INT)
      printf("%d\n", (int32_t)r);
    else
      printf("%lld\n", (long long)r);
  }
  jvmHeapFree();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool useJit = true, bench = false, selfTest = false, verifyIr = false, dumpIr = false;
  const char *classPath = nullptr, *methodName = nullptr;
  std::vector<int32_t> intArgs;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--interp")
      useJit = false;
    else if (a == "--jit")
      useJit = true;
    else if (a == "--test")
      selfTest = true;
    else if (a == "--bench")
      bench = selfTest = true;
    else if (a == "--verify-ir")
      verifyIr = true;
    else if (a == "--dump-ir")
      dumpIr = true;
    else if (!classPath)
      classPath = argv[i];
    else if (!methodName)
      methodName = argv[i];
    else
      intArgs.push_back((int32_t)strtol(argv[i], nullptr, 0));
  }
  if (!classPath || selfTest)
    return runSelfTest(bench, verifyIr || !bench, dumpIr);
  return runClassFile(classPath, methodName, intArgs, useJit, verifyIr, dumpIr);
}
