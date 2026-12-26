// rivr - proof-of-concept JavaScript subset VM + RIR SSA JIT using librivr.a
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// --- NaN-boxed 64-bit JSVal runtime & Hidden Classes (Shapes) ---

using JSVal = uint64_t;
static constexpr JSVal TAG_MASK = 0xffff000000000000ULL, PTR_MASK = 0x0000ffffffffffffULL;
static constexpr JSVal TAG_PRIM = 0xfff9000000000000ULL, TAG_OBJ = 0xfffa000000000000ULL;
static constexpr JSVal TAG_ARR = 0xfffb000000000000ULL, TAG_TYPED = 0xfffc000000000000ULL;
static constexpr JSVal TAG_STR = 0xfffd000000000000ULL, TAG_FUNC = 0xfffe000000000000ULL;
static constexpr JSVal JS_UNDEF = TAG_PRIM, JS_NULL = TAG_PRIM | 1, JS_FALSE = TAG_PRIM | 2, JS_TRUE = TAG_PRIM | 3;

static inline bool isNum(JSVal v) { return v < TAG_PRIM; }
static inline bool isTag(JSVal v, JSVal tag) { return (v & TAG_MASK) == tag; }
static inline JSVal fromNum(double d) {
  JSVal u = 0;
  memcpy(&u, &d, 8);
  return u >= TAG_PRIM ? 0x7ff8000000000000ULL : u;
}
static inline double asNum(JSVal v) {
  double d = 0.0;
  memcpy(&d, &v, 8);
  return d;
}
static inline JSVal fromPtr(JSVal tag, void* p) { return tag | ((uintptr_t)p & PTR_MASK); }
template <class T>
static inline T* asPtr(JSVal v) { return (T*)(uintptr_t)(v & PTR_MASK); }
static inline i64 f64Bits(double d) {
  i64 b = 0;
  memcpy(&b, &d, 8);
  return b;
}

enum TypedKind : u32 { TA_F64 = 0,
                       TA_I32 = 1 };
struct Shape {
  u32 id = 0, nslots = 0;
  std::unordered_map<u32, u32> propSlot, trans;
};
struct JSObject {
  u32 shapeId, cap;
  JSVal* slots;
};
struct JSArray {
  std::vector<JSVal> elems;
};
struct JSTypedArray {
  u32 kind, len;
  void* data;
};
struct JSString {
  std::string s;
};
struct JSFunc;

static inline double toNumber(JSVal v) {
  if (isNum(v))
    return asNum(v);
  return v == JS_TRUE ? 1.0 : (v == JS_FALSE || v == JS_NULL) ? 0.0
                                                              : std::nan("");
}
static inline int32_t toInt32(JSVal v) {
  double d = toNumber(v);
  if (!std::isfinite(d) || d == 0.0)
    return 0;
  double t = std::fmod(std::trunc(d), 4294967296.0);
  return (int32_t)(uint32_t)(t < 0.0 ? t + 4294967296.0 : t);
}
static inline bool isTruthy(JSVal v) {
  if (v == JS_UNDEF || v == JS_NULL || v == JS_FALSE)
    return false;
  if (isNum(v)) {
    double d = asNum(v);
    return d != 0.0 && !std::isnan(d);
  }
  return isTag(v, TAG_STR) ? !asPtr<JSString>(v)->s.empty() : true;
}

// --- Bytecode & Inline Caches ---

enum BinSub : u32 { B_ADD,
                    B_SUB,
                    B_MUL,
                    B_DIV,
                    B_MOD,
                    B_OR,
                    B_XOR,
                    B_AND,
                    B_SHL,
                    B_SHR,
                    B_USHR,
                    B_EQ,
                    B_NE,
                    B_SEQ,
                    B_SNE,
                    B_LT,
                    B_LE,
                    B_GT,
                    B_GE };
enum UnSub : u32 { U_NEG,
                   U_BNOT,
                   U_NOT };
enum MathSub : u32 { M_SQRT,
                     M_ABS,
                     M_FLOOR,
                     M_MIN,
                     M_MAX };
enum class BcOp : u8 {
  PushNum,
  PushVal,
  Pop,
  Dup,
  LoadLocal,
  StoreLocal,
  LoadGlobal,
  StoreGlobal,
  BinOp,
  UnOp,
  Jmp,
  JmpFalse,
  JmpTrue,
  NewObj,
  NewArr,
  NewTyped,
  GetProp,
  SetProp,
  GetElem,
  SetElem,
  CallFunc,
  CallVal,
  ArrPush,
  Math,
  Log,
  Ret
};
struct BcInst {
  BcOp op;
  u32 imm = 0, aux = 0;
};
static constexpr u32 IC_UNINIT = ~0u, IC_MEGA = ~1u;
struct PropIC {
  u32 propId = 0, shapeId = IC_UNINIT, slot = 0;
};
struct ElemIC {
  u32 kind = IC_UNINIT;
};
struct ForLoopHint {
  u32 headerPc = 0, bodyPc = 0, stepPc = 0, endPc = 0, ivLocal = 0, boundLocal = 0;
};
struct JSFunc {
  std::string name;
  u32 id = 0, nparams = 0, nlocals = 0, callCount = 0;
  std::vector<BcInst> code;
  std::vector<double> nums;
  std::vector<JSVal> vals;
  std::vector<std::vector<u32>> objLits;
  std::vector<PropIC> propICs;
  std::vector<ElemIC> elemICs;
  std::vector<ForLoopHint> loops;
  void* jitEntry = nullptr;
};
struct JitBundle {
  JitImage img;
  Obj obj;
};

struct JSRuntime {
  std::vector<Shape> shapes;
  std::unordered_map<std::string, u32> propIds, globalIds;
  std::vector<std::string> propNames;
  std::vector<JSVal> globals;
  std::vector<std::unique_ptr<JSFunc>> funcs;
  std::vector<std::unique_ptr<JSObject>> objects;
  std::vector<std::unique_ptr<JSArray>> arrays;
  std::vector<std::unique_ptr<JSTypedArray>> typedArrays;
  std::vector<std::unique_ptr<JSString>> strings;
  std::vector<std::unique_ptr<JitBundle>> jitBundles;
  u32 propLength = 0;
  bool jitEnabled = false, jitCompiled = false, verifyIr = false, dumpIr = false, quiet = false;
  u64 icSlowHits = 0;

  JSRuntime() {
    shapes.push_back(Shape{});
    propLength = internProp("length");
  }
  ~JSRuntime() {
    for (auto& o : objects)
      delete[] o->slots;
    for (auto& t : typedArrays)
      free(t->data);
  }
  u32 internProp(const std::string& s) {
    auto [it, ins] = propIds.emplace(s, (u32)propNames.size());
    if (ins)
      propNames.push_back(s);
    return it->second;
  }
  u32 internGlobal(const std::string& s) {
    auto [it, ins] = globalIds.emplace(s, (u32)globals.size());
    if (ins)
      globals.push_back(JS_UNDEF);
    return it->second;
  }
  u32 transitionShape(u32 sid, u32 pid) {
    auto it = shapes[sid].trans.find(pid);
    if (it != shapes[sid].trans.end())
      return it->second;
    Shape ns = shapes[sid];
    ns.id = (u32)shapes.size();
    ns.trans.clear();
    ns.propSlot[pid] = ns.nslots++;
    shapes[sid].trans[pid] = ns.id;
    shapes.push_back(std::move(ns));
    return (u32)shapes.size() - 1;
  }
  JSObject* newObject(u32 sid = 0) {
    u32 cap = std::max(4u, shapes[sid].nslots);
    JSVal* slots = new JSVal[cap];
    std::fill(slots, slots + cap, JS_UNDEF);
    objects.push_back(std::make_unique<JSObject>(JSObject{sid, cap, slots}));
    return objects.back().get();
  }
  JSArray* newArray(u32 n = 0) {
    arrays.push_back(std::make_unique<JSArray>());
    arrays.back()->elems.assign(n, JS_UNDEF);
    return arrays.back().get();
  }
  JSTypedArray* newTypedArray(u32 k, u32 len) {
    typedArrays.push_back(std::make_unique<JSTypedArray>(JSTypedArray{k, len, calloc(len ? len : 1, k == TA_F64 ? 8 : 4)}));
    return typedArrays.back().get();
  }
  JSString* newString(std::string s) {
    strings.push_back(std::make_unique<JSString>(JSString{std::move(s)}));
    return strings.back().get();
  }
  static void recProp(PropIC* ic, u32 sid, u32 slot) {
    if (!ic)
      return;
    if (ic->shapeId == IC_UNINIT) {
      ic->shapeId = sid;
      ic->slot = slot;
    } else if (ic->shapeId != sid)
      ic->shapeId = IC_MEGA;
  }
  static void recElem(ElemIC* ic, u32 k) {
    if (!ic)
      return;
    if (ic->kind == IC_UNINIT)
      ic->kind = k;
    else if (ic->kind != k)
      ic->kind = IC_MEGA;
  }

  JSVal getProp(JSVal objVal, u32 pid, PropIC* ic = nullptr) {
    if (isTag(objVal, TAG_OBJ)) {
      JSObject* o = asPtr<JSObject>(objVal);
      if (ic && ic->shapeId == o->shapeId)
        return o->slots[ic->slot];
      auto it = shapes[o->shapeId].propSlot.find(pid);
      if (it == shapes[o->shapeId].propSlot.end())
        return JS_UNDEF;
      recProp(ic, o->shapeId, it->second);
      return o->slots[it->second];
    }
    if (pid == propLength) {
      if (isTag(objVal, TAG_ARR))
        return fromNum((double)asPtr<JSArray>(objVal)->elems.size());
      if (isTag(objVal, TAG_TYPED))
        return fromNum((double)asPtr<JSTypedArray>(objVal)->len);
      if (isTag(objVal, TAG_STR))
        return fromNum((double)asPtr<JSString>(objVal)->s.size());
    }
    return JS_UNDEF;
  }

  void setProp(JSVal objVal, u32 pid, JSVal val, PropIC* ic = nullptr) {
    if (!isTag(objVal, TAG_OBJ))
      return;
    JSObject* o = asPtr<JSObject>(objVal);
    if (ic && ic->shapeId == o->shapeId) {
      o->slots[ic->slot] = val;
      return;
    }
    auto it = shapes[o->shapeId].propSlot.find(pid);
    u32 slot = 0;
    if (it != shapes[o->shapeId].propSlot.end())
      slot = it->second;
    else {
      u32 nsid = transitionShape(o->shapeId, pid);
      slot = shapes[nsid].propSlot[pid];
      if (slot >= o->cap) {
        u32 ncap = std::max(o->cap * 2, slot + 1);
        JSVal* ns = new JSVal[ncap];
        memcpy(ns, o->slots, o->cap * sizeof(JSVal));
        std::fill(ns + o->cap, ns + ncap, JS_UNDEF);
        delete[] o->slots;
        o->slots = ns;
        o->cap = ncap;
      }
      o->shapeId = nsid;
    }
    o->slots[slot] = val;
    recProp(ic, o->shapeId, slot);
  }

  JSVal getElem(JSVal objVal, JSVal idxVal, ElemIC* ic = nullptr) {
    if (isTag(objVal, TAG_TYPED)) {
      JSTypedArray* t = asPtr<JSTypedArray>(objVal);
      recElem(ic, t->kind);
      int64_t i = (int64_t)toNumber(idxVal);
      return (i >= 0 && (uint64_t)i < t->len) ? fromNum(t->kind == TA_F64 ? ((double*)t->data)[i] : (double)((int32_t*)t->data)[i]) : JS_UNDEF;
    }
    if (isTag(objVal, TAG_ARR)) {
      auto& el = asPtr<JSArray>(objVal)->elems;
      int64_t i = (int64_t)toNumber(idxVal);
      return (i >= 0 && (uint64_t)i < el.size()) ? el[(size_t)i] : JS_UNDEF;
    }
    if (isTag(objVal, TAG_OBJ) && isTag(idxVal, TAG_STR))
      return getProp(objVal, internProp(asPtr<JSString>(idxVal)->s));
    return JS_UNDEF;
  }

  void setElem(JSVal objVal, JSVal idxVal, JSVal val, ElemIC* ic = nullptr) {
    if (isTag(objVal, TAG_TYPED)) {
      JSTypedArray* t = asPtr<JSTypedArray>(objVal);
      recElem(ic, t->kind);
      int64_t i = (int64_t)toNumber(idxVal);
      if (i < 0 || (uint64_t)i >= t->len)
        return;
      if (t->kind == TA_F64)
        ((double*)t->data)[i] = toNumber(val);
      else
        ((int32_t*)t->data)[i] = toInt32(val);
    } else if (isTag(objVal, TAG_ARR)) {
      auto& el = asPtr<JSArray>(objVal)->elems;
      int64_t i = (int64_t)toNumber(idxVal);
      if (i < 0)
        return;
      if ((size_t)i >= el.size())
        el.resize((size_t)i + 1, JS_UNDEF);
      el[(size_t)i] = val;
    } else if (isTag(objVal, TAG_OBJ) && isTag(idxVal, TAG_STR))
      setProp(objVal, internProp(asPtr<JSString>(idxVal)->s), val);
  }

  std::string toString(JSVal v) {
    if (isNum(v)) {
      double d = asNum(v);
      if (std::isnan(d))
        return "NaN";
      if (std::isinf(d))
        return d < 0 ? "-Infinity" : "Infinity";
      char buf[64];
      snprintf(buf, sizeof buf, "%.15g", d);
      return buf;
    }
    if (isTag(v, TAG_STR))
      return asPtr<JSString>(v)->s;
    if (v == JS_UNDEF)
      return "undefined";
    if (v == JS_NULL)
      return "null";
    if (v == JS_TRUE)
      return "true";
    if (v == JS_FALSE)
      return "false";
    return isTag(v, TAG_OBJ) ? "[object Object]" : isTag(v, TAG_ARR) ? "[Array]"
                                               : isTag(v, TAG_TYPED) ? "[TypedArray]"
                                                                     : "[Function]";
  }

  JSVal evalBin(u32 sub, JSVal a, JSVal b) {
    if (sub == B_ADD && (isTag(a, TAG_STR) || isTag(b, TAG_STR)))
      return fromPtr(TAG_STR, newString(toString(a) + toString(b)));
    if (sub <= B_MOD) {
      double x = toNumber(a), y = toNumber(b);
      return fromNum(sub == B_ADD ? x + y : sub == B_SUB ? x - y
                                        : sub == B_MUL   ? x * y
                                        : sub == B_DIV   ? x / y
                                                         : std::fmod(x, y));
    }
    if (sub <= B_USHR) {
      int32_t x = toInt32(a), y = toInt32(b);
      if (sub == B_USHR)
        return fromNum((double)((uint32_t)x >> (y & 31)));
      return fromNum((double)(sub == B_OR ? (x | y) : sub == B_XOR ? (x ^ y)
                                                  : sub == B_AND   ? (x & y)
                                                  : sub == B_SHL   ? (x << (y & 31))
                                                                   : (x >> (y & 31))));
    }
    if (sub == B_SEQ || sub == B_SNE) {
      bool eq = (isNum(a) && isNum(b))                     ? (asNum(a) == asNum(b))
                : (isTag(a, TAG_STR) && isTag(b, TAG_STR)) ? (asPtr<JSString>(a)->s == asPtr<JSString>(b)->s)
                                                           : (a == b);
      return (eq ^ (sub == B_SNE)) ? JS_TRUE : JS_FALSE;
    }
    if (sub == B_EQ || sub == B_NE) {
      bool eq = ((a == JS_NULL && b == JS_UNDEF) || (a == JS_UNDEF && b == JS_NULL))
                    ? true
                : (isNum(a) || isNum(b)) ? ((a == JS_UNDEF || a == JS_NULL || b == JS_UNDEF || b == JS_NULL) ? false : toNumber(a) == toNumber(b))
                                         : (evalBin(B_SEQ, a, b) == JS_TRUE);
      return (eq ^ (sub == B_NE)) ? JS_TRUE : JS_FALSE;
    }
    double x = toNumber(a), y = toNumber(b);
    bool r = sub == B_LT ? x < y : sub == B_LE ? x <= y
                               : sub == B_GT   ? x > y
                                               : x >= y;
    return r ? JS_TRUE : JS_FALSE;
  }

  JSVal runFunc(JSFunc* fn, const JSVal* args, u32 argc);
  bool compileAllJit();
};

// --- Host callbacks exposed to JIT via JitSym ---

static JSVal js_getprop(JSRuntime* rt, JSVal o, uint64_t p) { return rt->icSlowHits++, rt->getProp(o, (u32)p); }
static JSVal js_setprop(JSRuntime* rt, JSVal o, uint64_t p, JSVal v) { return rt->icSlowHits++, rt->setProp(o, (u32)p, v), v; }
static JSVal js_getelem(JSRuntime* rt, JSVal o, JSVal i) { return rt->icSlowHits++, rt->getElem(o, i); }
static JSVal js_setelem(JSRuntime* rt, JSVal o, JSVal i, JSVal v) { return rt->icSlowHits++, rt->setElem(o, i, v), v; }
static JSVal js_binop(JSRuntime* rt, uint64_t sub, JSVal a, JSVal b) { return rt->evalBin((u32)sub, a, b); }
static uint64_t js_truthy(JSVal v) { return isTruthy(v) ? 1 : 0; }
static JSVal js_load_global(JSRuntime* rt, uint64_t i) { return rt->globals[(size_t)i]; }
static JSVal js_store_global(JSRuntime* rt, uint64_t i, JSVal v) { return rt->globals[(size_t)i] = v; }
static JSVal js_new_obj(JSRuntime* rt, uint64_t fid, uint64_t lit, JSVal* vals) {
  const auto& props = rt->funcs[(size_t)fid]->objLits[(size_t)lit];
  u32 sid = 0;
  for (u32 pid : props)
    sid = rt->transitionShape(sid, pid);
  JSObject* o = rt->newObject(sid);
  for (size_t i = 0; i < props.size(); i++)
    o->slots[i] = vals[i];
  return fromPtr(TAG_OBJ, o);
}
static JSVal js_new_arr(JSRuntime* rt, uint64_t n, JSVal* vals) {
  JSArray* a = rt->newArray((u32)n);
  for (uint64_t i = 0; i < n; i++)
    a->elems[(size_t)i] = vals[i];
  return fromPtr(TAG_ARR, a);
}
static JSVal js_new_typed(JSRuntime* rt, uint64_t k, JSVal len) {
  return fromPtr(TAG_TYPED, rt->newTypedArray((u32)k, (u32)std::max<int64_t>(0, (int64_t)toNumber(len))));
}
static JSVal js_arr_push(JSVal arr, JSVal v) {
  if (!isTag(arr, TAG_ARR))
    return JS_UNDEF;
  auto& el = asPtr<JSArray>(arr)->elems;
  el.push_back(v);
  return fromNum((double)el.size());
}
static JSVal js_call_val(JSRuntime* rt, JSVal callee, uint64_t argc, JSVal* args) {
  return isTag(callee, TAG_FUNC) ? rt->runFunc(asPtr<JSFunc>(callee), args, (u32)argc) : JS_UNDEF;
}
static JSVal js_console_log(JSRuntime* rt, uint64_t argc, JSVal* args) {
  if (rt->quiet)
    return JS_UNDEF;
  for (uint64_t i = 0; i < argc; i++) {
    if (i)
      fputc(' ', stdout);
    std::string s = rt->toString(args[i]);
    fwrite(s.data(), 1, s.size(), stdout);
  }
  fputc('\n', stdout);
  return JS_UNDEF;
}

// --- Lexer ---

// Single-char punctuation uses ASCII directly; multi-char / keywords start at 128.
static constexpr int T_EOF = 0, T_ID = 128, T_NUM = 129, T_STR = 130, T_LET = 131, T_CONST = 132, T_VAR = 133,
                     T_FN = 134, T_RET = 135, T_IF = 136, T_ELSE = 137, T_WHILE = 138, T_FOR = 139, T_BREAK = 140,
                     T_CONT = 141, T_TRUE = 142, T_FALSE = 143, T_NULL = 144, T_UNDEF = 145, T_NEW = 146,
                     T_PLUSEQ = 147, T_MINUSEQ = 148, T_STAREQ = 149, T_SLASHEQ = 150, T_INC = 151, T_DEC = 152,
                     T_EQ = 153, T_NE = 154, T_SEQ = 155, T_SNE = 156, T_LE = 157, T_GE = 158,
                     T_SHL = 159, T_SHR = 160, T_USHR = 161, T_ANDAND = 162, T_OROR = 163;
struct Lexer {
  std::string_view src;
  size_t pos = 0;
  int kind = T_EOF;
  std::string text;
  double num = 0.0;

  explicit Lexer(std::string_view s) : src(s) { next(); }
  char peek(size_t o = 0) const { return pos + o < src.size() ? src[pos + o] : '\0'; }
  static bool id0(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$'; }
  static bool id1(char c) { return id0(c) || (c >= '0' && c <= '9'); }

  int next() {
    while (pos < src.size()) {
      char c = src[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        pos++;
      else if (c == '/' && peek(1) == '/') {
        while (pos < src.size() && src[pos] != '\n')
          pos++;
      } else if (c == '/' && peek(1) == '*') {
        for (pos += 2; pos + 1 < src.size() && !(src[pos] == '*' && src[pos + 1] == '/'); pos++)
          ;
        pos = std::min(src.size(), pos + 2);
      } else
        break;
    }
    text.clear();
    if (pos >= src.size())
      return kind = T_EOF;
    char c = src[pos];
    if (id0(c)) {
      size_t s = pos;
      while (pos < src.size() && id1(src[pos]))
        pos++;
      text.assign(src.substr(s, pos - s));
      static constexpr struct {
        const char* s;
        int k;
      } kw[] = {
          {"let", T_LET}, {"const", T_CONST}, {"var", T_VAR}, {"function", T_FN}, {"return", T_RET}, {"if", T_IF}, {"else", T_ELSE}, {"while", T_WHILE}, {"for", T_FOR}, {"break", T_BREAK}, {"continue", T_CONT}, {"true", T_TRUE}, {"false", T_FALSE}, {"null", T_NULL}, {"undefined", T_UNDEF}, {"new", T_NEW}};
      for (const auto& e : kw)
        if (text == e.s)
          return kind = e.k;
      return kind = T_ID;
    }
    if ((c >= '0' && c <= '9') || (c == '.' && peek(1) >= '0' && peek(1) <= '9')) {
      const char* beg = src.data() + pos;
      char* end = nullptr;
      num = (c == '0' && (peek(1) == 'x' || peek(1) == 'X')) ? (double)strtoull(beg, &end, 16) : strtod(beg, &end);
      pos = (size_t)(end - src.data());
      return kind = T_NUM;
    }
    if (c == '"' || c == '\'') {
      char q = src[pos++];
      while (pos < src.size() && src[pos] != q)
        if (src[pos] == '\\' && pos + 1 < src.size()) {
          char e = src[++pos];
          pos++;
          text.push_back(e == 'n' ? '\n' : e == 't' ? '\t'
                                       : e == 'r'   ? '\r'
                                                    : e);
        } else
          text.push_back(src[pos++]);
      if (pos < src.size())
        pos++;
      return kind = T_STR;
    }
    pos++;
    auto eat = [&](char ch) { return peek() == ch ? (pos++, true) : false; };
    if (c == '+')
      return kind = eat('+') ? T_INC : eat('=') ? T_PLUSEQ
                                                : '+';
    if (c == '-')
      return kind = eat('-') ? T_DEC : eat('=') ? T_MINUSEQ
                                                : '-';
    if (c == '*')
      return kind = eat('=') ? T_STAREQ : '*';
    if (c == '/')
      return kind = eat('=') ? T_SLASHEQ : '/';
    if (c == '&')
      return kind = eat('&') ? T_ANDAND : '&';
    if (c == '|')
      return kind = eat('|') ? T_OROR : '|';
    if (c == '=')
      return kind = eat('=') ? (eat('=') ? T_SEQ : T_EQ) : '=';
    if (c == '!')
      return kind = eat('=') ? (eat('=') ? T_SNE : T_NE) : '!';
    if (c == '<')
      return kind = eat('<') ? T_SHL : eat('=') ? T_LE
                                                : '<';
    if (c == '>')
      return kind = eat('>') ? (eat('>') ? T_USHR : T_SHR) : eat('=') ? T_GE
                                                                      : '>';
    return kind = (unsigned char)c;
  }
};

// --- Recursive-Descent Parser + Bytecode Compiler ---

struct Parser {
  JSRuntime& rt;
  Lexer lex;
  JSFunc* fn = nullptr;
  bool isGlobal = true;
  std::vector<std::unordered_map<std::string, u32>> scopes;
  std::vector<std::pair<std::vector<u32>, std::vector<u32>>> loops;
  std::unordered_map<std::string, u32> funcByName;
  struct LVal {
    enum Kind { None,
                Local,
                Global,
                Prop,
                Elem } kind = None;
    u32 idx = 0;
  };

  Parser(JSRuntime& r, std::string_view src) : rt(r), lex(src) {}
  void expect(int k) {
    if (lex.kind != k) {
      fprintf(stderr, "jsjit: parse error near '%s'\n", lex.text.c_str());
      exit(1);
    }
    lex.next();
  }
  bool match(int k) { return lex.kind == k ? (lex.next(), true) : false; }
  u32 curPc() const { return (u32)fn->code.size(); }
  u32 emit(BcOp op, u32 imm = 0, u32 aux = 0) { return fn->code.push_back(BcInst{op, imm, aux}), curPc() - 1; }
  void patch(u32 pc, u32 tgt) { fn->code[pc].imm = tgt; }
  u32 emitNum(double d) { return fn->nums.push_back(d), emit(BcOp::PushNum, (u32)fn->nums.size() - 1); }
  u32 emitVal(JSVal v) { return fn->vals.push_back(v), emit(BcOp::PushVal, (u32)fn->vals.size() - 1); }
  u32 allocLocal(const std::string& name = "") {
    u32 s = fn->nlocals++;
    if (!name.empty() && !scopes.empty())
      scopes.back()[name] = s;
    return s;
  }
  int lookupLocal(const std::string& name) {
    for (int i = (int)scopes.size() - 1; i >= 0; i--)
      if (auto it = scopes[(size_t)i].find(name); it != scopes[(size_t)i].end())
        return (int)it->second;
    return -1;
  }

  JSFunc* parseProgram(std::string_view src) {
    auto addFn = [&](const std::string& name) {
      rt.funcs.push_back(std::make_unique<JSFunc>());
      JSFunc* f = rt.funcs.back().get();
      f->name = name;
      f->id = (u32)rt.funcs.size() - 1;
      return f;
    };
    JSFunc* mainFn = addFn("__main__");
    Lexer l(src);
    for (int d = 0; l.kind != T_EOF; l.next()) {
      d += (l.kind == '{') - (l.kind == '}');
      if (d == 0 && l.kind == T_FN) {
        l.next();
        if (l.kind == T_ID && !funcByName.count(l.text)) {
          JSFunc* f = addFn(l.text);
          funcByName[l.text] = f->id;
          rt.globals[rt.internGlobal(l.text)] = fromPtr(TAG_FUNC, f);
        }
      }
    }
    fn = mainFn;
    while (lex.kind != T_EOF)
      if (lex.kind == T_FN)
        parseFuncDecl();
      else
        parseStmt();
    emitVal(JS_UNDEF);
    emit(BcOp::Ret);
    return mainFn;
  }

  void parseFuncDecl() {
    expect(T_FN);
    std::string name = lex.text;
    expect(T_ID);
    JSFunc* prevFn = fn;
    bool prevG = isGlobal;
    auto prevSc = std::move(scopes);
    auto prevLp = std::move(loops);
    fn = rt.funcs[funcByName[name]].get();
    isGlobal = false;
    scopes = {{}};
    loops.clear();
    expect('(');
    while (lex.kind != ')') {
      allocLocal(lex.text);
      expect(T_ID);
      fn->nparams++;
      if (!match(','))
        break;
    }
    expect(')');
    parseBlock();
    emitVal(JS_UNDEF);
    emit(BcOp::Ret);
    fn = prevFn;
    isGlobal = prevG;
    scopes = std::move(prevSc);
    loops = std::move(prevLp);
  }

  void parseBlock() {
    expect('{');
    if (!isGlobal)
      scopes.emplace_back();
    while (lex.kind != '}' && lex.kind != T_EOF)
      parseStmt();
    expect('}');
    if (!isGlobal)
      scopes.pop_back();
  }

  void parseVarDecl(bool semi) {
    lex.next();
    do {
      std::string name = lex.text;
      expect(T_ID);
      u32 slot = isGlobal ? rt.internGlobal(name) : allocLocal(name);
      if (match('='))
        parseAssign();
      else
        emitVal(JS_UNDEF);
      emit(isGlobal ? BcOp::StoreGlobal : BcOp::StoreLocal, slot);
      emit(BcOp::Pop);
    } while (match(','));
    if (semi)
      match(';');
  }

  void parseStmt() {
    if (lex.kind == '{')
      return parseBlock();
    if (match(';'))
      return;
    if (lex.kind == T_LET || lex.kind == T_CONST || lex.kind == T_VAR)
      return parseVarDecl(true);
    if (match(T_RET)) {
      if (lex.kind == ';' || lex.kind == '}')
        emitVal(JS_UNDEF);
      else
        parseAssign();
      match(';');
      emit(BcOp::Ret);
      return;
    }
    if (match(T_IF)) {
      expect('(');
      parseAssign();
      expect(')');
      u32 jf = emit(BcOp::JmpFalse);
      parseStmt();
      if (match(T_ELSE)) {
        u32 je = emit(BcOp::Jmp);
        patch(jf, curPc());
        parseStmt();
        patch(je, curPc());
      } else
        patch(jf, curPc());
      return;
    }
    if (match(T_WHILE)) {
      u32 cPc = curPc();
      expect('(');
      parseAssign();
      expect(')');
      u32 jf = emit(BcOp::JmpFalse);
      loops.emplace_back();
      parseStmt();
      emit(BcOp::Jmp, cPc);
      u32 endPc = curPc();
      patch(jf, endPc);
      for (u32 p : loops.back().first)
        patch(p, endPc);
      for (u32 p : loops.back().second)
        patch(p, cPc);
      loops.pop_back();
      return;
    }
    if (match(T_FOR)) {
      expect('(');
      if (!isGlobal)
        scopes.emplace_back();
      if (lex.kind == T_LET || lex.kind == T_CONST || lex.kind == T_VAR)
        parseVarDecl(false);
      else if (lex.kind != ';') {
        parseAssign();
        emit(BcOp::Pop);
      }
      expect(';');
      u32 hdr = curPc(), jf = ~0u;
      if (lex.kind != ';') {
        parseAssign();
        jf = emit(BcOp::JmpFalse);
      }
      expect(';');
      u32 body = curPc();
      std::vector<BcInst> step;
      if (lex.kind != ')') {
        size_t mark = fn->code.size();
        parseAssign();
        emit(BcOp::Pop);
        step.assign(fn->code.begin() + (ptrdiff_t)mark, fn->code.end());
        fn->code.resize(mark);
      }
      expect(')');
      loops.emplace_back();
      parseStmt();
      u32 stepPc = curPc();
      fn->code.insert(fn->code.end(), step.begin(), step.end());
      emit(BcOp::Jmp, hdr);
      u32 endPc = curPc();
      if (jf != ~0u)
        patch(jf, endPc);
      for (u32 p : loops.back().first)
        patch(p, endPc);
      for (u32 p : loops.back().second)
        patch(p, stepPc);
      loops.pop_back();
      // Detect simple counted `for (...; i < n; i++)` for hoisted-bounds unboxed JIT loop.
      if (!isGlobal && jf != ~0u && body == hdr + 4 && fn->code[hdr].op == BcOp::LoadLocal &&
          fn->code[hdr + 1].op == BcOp::LoadLocal && fn->code[hdr + 2].op == BcOp::BinOp && fn->code[hdr + 2].imm == B_LT) {
        u32 iv = fn->code[hdr].imm, bnd = fn->code[hdr + 1].imm;
        size_t sn = step.size();
        bool inc = (sn == 5 && step[0].op == BcOp::LoadLocal && step[0].imm == iv && step[1].op == BcOp::PushNum &&
                    fn->nums[step[1].imm] == 1.0 && step[2].op == BcOp::BinOp && step[2].imm == B_ADD && step[3].op == BcOp::StoreLocal && step[3].imm == iv) ||
                   (sn == 7 && step[0].op == BcOp::LoadLocal && step[0].imm == iv && step[1].op == BcOp::Dup &&
                    step[2].op == BcOp::PushNum && fn->nums[step[2].imm] == 1.0 && step[3].op == BcOp::BinOp && step[3].imm == B_ADD &&
                    step[4].op == BcOp::StoreLocal && step[4].imm == iv);
        if (inc)
          fn->loops.push_back(ForLoopHint{hdr, body, stepPc, endPc, iv, bnd});
      }
      if (!isGlobal)
        scopes.pop_back();
      return;
    }
    if (match(T_BREAK)) {
      match(';');
      loops.back().first.push_back(emit(BcOp::Jmp));
      return;
    }
    if (match(T_CONT)) {
      match(';');
      loops.back().second.push_back(emit(BcOp::Jmp));
      return;
    }
    parseAssign();
    emit(BcOp::Pop);
    match(';');
  }

  void parseAssign() {
    LVal lv;
    parseBin(1, &lv);
    if (match('?')) {
      u32 jf = emit(BcOp::JmpFalse);
      parseAssign();
      expect(':');
      u32 je = emit(BcOp::Jmp);
      patch(jf, curPc());
      parseAssign();
      patch(je, curPc());
      return;
    }
    int k = lex.kind;
    if (k != '=' && k != T_PLUSEQ && k != T_MINUSEQ && k != T_STAREQ && k != T_SLASHEQ)
      return;
    lex.next();
    u32 sub = k == T_PLUSEQ ? B_ADD : k == T_MINUSEQ ? B_SUB
                                  : k == T_STAREQ    ? B_MUL
                                                     : B_DIV;
    if (lv.kind == LVal::Local || lv.kind == LVal::Global) {
      if (k == '=')
        fn->code.pop_back();
      parseAssign();
      if (k != '=')
        emit(BcOp::BinOp, sub);
      emit(lv.kind == LVal::Local ? BcOp::StoreLocal : BcOp::StoreGlobal, lv.idx);
    } else if (lv.kind == LVal::Prop) {
      fn->code.pop_back();
      if (k != '=') {
        emit(BcOp::Dup);
        emit(BcOp::GetProp, lv.idx);
      }
      parseAssign();
      if (k != '=')
        emit(BcOp::BinOp, sub);
      emit(BcOp::SetProp, lv.idx);
    } else if (lv.kind == LVal::Elem) {
      fn->code.pop_back();
      if (k == '=')
        parseAssign();
      else {
        u32 ti = allocLocal(), to = allocLocal();
        emit(BcOp::StoreLocal, ti);
        emit(BcOp::Pop);
        emit(BcOp::StoreLocal, to);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, to);
        emit(BcOp::LoadLocal, ti);
        emit(BcOp::LoadLocal, to);
        emit(BcOp::LoadLocal, ti);
        emit(BcOp::GetElem, lv.idx);
        parseAssign();
        emit(BcOp::BinOp, sub);
      }
      emit(BcOp::SetElem, lv.idx);
    } else {
      fprintf(stderr, "jsjit: invalid assignment target\n");
      exit(1);
    }
  }

  static int binPrec(int k, u32& sub) {
    static constexpr struct {
      int tok, prec;
      u32 sub;
    } tbl[] = {
        {T_OROR, 1, 0}, {T_ANDAND, 2, 0}, {'|', 3, B_OR}, {'^', 4, B_XOR}, {'&', 5, B_AND}, {T_EQ, 6, B_EQ}, {T_NE, 6, B_NE}, {T_SEQ, 6, B_SEQ}, {T_SNE, 6, B_SNE}, {'<', 7, B_LT}, {T_LE, 7, B_LE}, {'>', 7, B_GT}, {T_GE, 7, B_GE}, {T_SHL, 8, B_SHL}, {T_SHR, 8, B_SHR}, {T_USHR, 8, B_USHR}, {'+', 9, B_ADD}, {'-', 9, B_SUB}, {'*', 10, B_MUL}, {'/', 10, B_DIV}, {'%', 10, B_MOD}};
    for (const auto& e : tbl)
      if (e.tok == k)
        return sub = e.sub, e.prec;
    return 0;
  }

  void parseBin(int minP, LVal* lv) {
    parseUnary(lv);
    for (;;) {
      u32 sub = 0;
      int k = lex.kind, p = binPrec(k, sub);
      if (p < minP)
        break;
      if (lv)
        lv->kind = LVal::None;
      lex.next();
      if (k == T_OROR || k == T_ANDAND) {
        emit(BcOp::Dup);
        u32 j = emit(k == T_OROR ? BcOp::JmpTrue : BcOp::JmpFalse);
        emit(BcOp::Pop);
        parseBin(p + 1, nullptr);
        patch(j, curPc());
      } else {
        parseBin(p + 1, nullptr);
        emit(BcOp::BinOp, sub);
      }
    }
  }

  void emitIncDec(const LVal& lv, bool inc, bool post) {
    u32 sub = inc ? B_ADD : B_SUB;
    if (lv.kind == LVal::Local || lv.kind == LVal::Global) {
      if (post)
        emit(BcOp::Dup);
      emitNum(1.0);
      emit(BcOp::BinOp, sub);
      emit(lv.kind == LVal::Local ? BcOp::StoreLocal : BcOp::StoreGlobal, lv.idx);
      if (post)
        emit(BcOp::Pop);
    } else if (lv.kind == LVal::Prop) {
      fn->code.pop_back();
      if (post) {
        u32 to = allocLocal(), told = allocLocal();
        emit(BcOp::StoreLocal, to);
        emit(BcOp::GetProp, lv.idx);
        emit(BcOp::StoreLocal, told);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, to);
        emit(BcOp::LoadLocal, told);
        emitNum(1.0);
        emit(BcOp::BinOp, sub);
        emit(BcOp::SetProp, lv.idx);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, told);
      } else {
        emit(BcOp::Dup);
        emit(BcOp::GetProp, lv.idx);
        emitNum(1.0);
        emit(BcOp::BinOp, sub);
        emit(BcOp::SetProp, lv.idx);
      }
    } else if (lv.kind == LVal::Elem) {
      fn->code.pop_back();
      u32 ti = allocLocal(), to = allocLocal(), told = allocLocal();
      emit(BcOp::StoreLocal, ti);
      emit(BcOp::Pop);
      emit(BcOp::StoreLocal, to);
      emit(BcOp::Pop);
      emit(BcOp::LoadLocal, to);
      emit(BcOp::LoadLocal, ti);
      emit(BcOp::GetElem, lv.idx);
      emit(BcOp::StoreLocal, told);
      emit(BcOp::Pop);
      emit(BcOp::LoadLocal, to);
      emit(BcOp::LoadLocal, ti);
      emit(BcOp::LoadLocal, told);
      emitNum(1.0);
      emit(BcOp::BinOp, sub);
      emit(BcOp::SetElem, lv.idx);
      if (post) {
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, told);
      }
    } else {
      fprintf(stderr, "jsjit: invalid ++/-- target\n");
      exit(1);
    }
  }

  void parseUnary(LVal* lv) {
    int k = lex.kind;
    if (k == '-' || k == '+' || k == '!' || k == '~') {
      if (lv)
        lv->kind = LVal::None;
      lex.next();
      parseUnary(nullptr);
      if (k != '+')
        emit(BcOp::UnOp, k == '-' ? U_NEG : k == '!' ? U_NOT
                                                     : U_BNOT);
      return;
    }
    if (k == T_INC || k == T_DEC) {
      if (lv)
        lv->kind = LVal::None;
      lex.next();
      LVal sub;
      parsePostfix(&sub);
      emitIncDec(sub, k == T_INC, false);
      return;
    }
    parsePostfix(lv);
  }

  u32 parseArgs() {
    u32 n = 0;
    if (lex.kind != ')')
      do {
        parseAssign();
        n++;
      } while (match(','));
    expect(')');
    return n;
  }

  void parsePostfix(LVal* lv) {
    LVal cur;
    std::string id = lex.kind == T_ID ? lex.text : "";
    parsePrimary(&cur);
    for (;;) {
      if (match('.')) {
        std::string prop = lex.text;
        expect(T_ID);
        if (id == "Math" && match('(')) {
          fn->code.pop_back();
          parseArgs();
          u32 m = prop == "sqrt" ? M_SQRT : prop == "abs" ? M_ABS
                                        : prop == "floor" ? M_FLOOR
                                        : prop == "min"   ? M_MIN
                                                          : M_MAX;
          emit(BcOp::Math, m);
          cur.kind = LVal::None;
        } else if (id == "console" && prop == "log" && match('(')) {
          fn->code.pop_back();
          emit(BcOp::Log, parseArgs());
          cur.kind = LVal::None;
        } else if (prop == "push" && match('(')) {
          parseArgs();
          emit(BcOp::ArrPush);
          cur.kind = LVal::None;
        } else {
          u32 ic = (u32)fn->propICs.size();
          fn->propICs.push_back(PropIC{rt.internProp(prop), IC_UNINIT, 0});
          emit(BcOp::GetProp, ic);
          cur = {LVal::Prop, ic};
        }
        id.clear();
      } else if (match('[')) {
        parseAssign();
        expect(']');
        u32 ic = (u32)fn->elemICs.size();
        fn->elemICs.push_back(ElemIC{IC_UNINIT});
        emit(BcOp::GetElem, ic);
        cur = {LVal::Elem, ic};
        id.clear();
      } else if (match('(')) {
        auto it = (!id.empty() && lookupLocal(id) < 0) ? funcByName.find(id) : funcByName.end();
        bool dir = it != funcByName.end();
        if (dir)
          fn->code.pop_back();
        u32 n = parseArgs();
        emit(dir ? BcOp::CallFunc : BcOp::CallVal, dir ? it->second : n, dir ? n : 0);
        cur.kind = LVal::None;
        id.clear();
      } else if (lex.kind == T_INC || lex.kind == T_DEC) {
        bool inc = lex.kind == T_INC;
        lex.next();
        emitIncDec(cur, inc, true);
        cur.kind = LVal::None;
        id.clear();
      } else
        break;
    }
    if (lv)
      *lv = cur;
  }

  void parsePrimary(LVal* lv) {
    int k = lex.kind;
    if (k == T_NUM) {
      emitNum(lex.num);
      lex.next();
    } else if (k == T_STR) {
      emitVal(fromPtr(TAG_STR, rt.newString(lex.text)));
      lex.next();
    } else if (k == T_TRUE || k == T_FALSE || k == T_NULL || k == T_UNDEF) {
      emitVal(k == T_TRUE ? JS_TRUE : k == T_FALSE ? JS_FALSE
                                  : k == T_NULL    ? JS_NULL
                                                   : JS_UNDEF);
      lex.next();
    } else if (k == T_ID) {
      std::string name = lex.text;
      lex.next();
      int loc = lookupLocal(name);
      if (loc >= 0) {
        emit(BcOp::LoadLocal, (u32)loc);
        *lv = {LVal::Local, (u32)loc};
      } else {
        u32 gid = rt.internGlobal(name);
        emit(BcOp::LoadGlobal, gid);
        *lv = {LVal::Global, gid};
      }
    } else if (match('(')) {
      parseAssign();
      expect(')');
    } else if (match('[')) {
      u32 n = 0;
      while (lex.kind != ']') {
        parseAssign();
        n++;
        if (!match(','))
          break;
      }
      expect(']');
      emit(BcOp::NewArr, n);
    } else if (match('{')) {
      std::vector<u32> props;
      while (lex.kind != '}') {
        std::string key = lex.text;
        lex.next();
        expect(':');
        parseAssign();
        props.push_back(rt.internProp(key));
        if (!match(','))
          break;
      }
      expect('}');
      fn->objLits.push_back(std::move(props));
      emit(BcOp::NewObj, (u32)fn->objLits.size() - 1);
    } else if (match(T_NEW)) {
      std::string cls = lex.text;
      expect(T_ID);
      expect('(');
      parseAssign();
      expect(')');
      emit(BcOp::NewTyped, cls == "Float64Array" ? TA_F64 : TA_I32);
    } else {
      fprintf(stderr, "jsjit: unexpected token '%s'\n", lex.text.c_str());
      exit(1);
    }
  }
};

// --- Bytecode VM Interpreter & Native Dispatch ---

static JSVal callJitEntry(void* fn, u32 n, const JSVal* args, u32 argc) {
  JSVal a[8] = {JS_UNDEF, JS_UNDEF, JS_UNDEF, JS_UNDEF, JS_UNDEF, JS_UNDEF, JS_UNDEF, JS_UNDEF};
  for (u32 i = 0; i < n && i < argc && i < 8; i++)
    a[i] = args[i];
  switch (n) {
  case 0: return ((JSVal (*)())fn)();
  case 1: return ((JSVal (*)(JSVal))fn)(a[0]);
  case 2: return ((JSVal (*)(JSVal, JSVal))fn)(a[0], a[1]);
  case 3: return ((JSVal (*)(JSVal, JSVal, JSVal))fn)(a[0], a[1], a[2]);
  case 4: return ((JSVal (*)(JSVal, JSVal, JSVal, JSVal))fn)(a[0], a[1], a[2], a[3]);
  case 5: return ((JSVal (*)(JSVal, JSVal, JSVal, JSVal, JSVal))fn)(a[0], a[1], a[2], a[3], a[4]);
  case 6: return ((JSVal (*)(JSVal, JSVal, JSVal, JSVal, JSVal, JSVal))fn)(a[0], a[1], a[2], a[3], a[4], a[5]);
  case 7: return ((JSVal (*)(JSVal, JSVal, JSVal, JSVal, JSVal, JSVal, JSVal))fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
  default: return ((JSVal (*)(JSVal, JSVal, JSVal, JSVal, JSVal, JSVal, JSVal, JSVal))fn)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
  }
}

JSVal JSRuntime::runFunc(JSFunc* fn, const JSVal* args, u32 argc) {
  if (jitEnabled) {
    if (!fn->jitEntry && !jitCompiled && fn->id > 0 && ++fn->callCount >= 2)
      compileAllJit();
    if (fn->jitEntry)
      return callJitEntry(fn->jitEntry, fn->nparams, args, argc);
  }
  std::vector<JSVal> locals(fn->nlocals, JS_UNDEF), st;
  st.reserve(32);
  for (u32 i = 0; i < fn->nparams && i < argc; i++)
    locals[i] = args[i];
  auto pop = [&]() { JSVal v = st.back(); st.pop_back(); return v; };
  for (size_t pc = 0; pc < fn->code.size();) {
    const BcInst& in = fn->code[pc++];
    switch (in.op) {
    case BcOp::PushNum: st.push_back(fromNum(fn->nums[in.imm])); break;
    case BcOp::PushVal: st.push_back(fn->vals[in.imm]); break;
    case BcOp::Pop: st.pop_back(); break;
    case BcOp::Dup: st.push_back(st.back()); break;
    case BcOp::LoadLocal: st.push_back(locals[in.imm]); break;
    case BcOp::StoreLocal: locals[in.imm] = st.back(); break;
    case BcOp::LoadGlobal: st.push_back(globals[in.imm]); break;
    case BcOp::StoreGlobal: globals[in.imm] = st.back(); break;
    case BcOp::BinOp: {
      JSVal b = pop();
      st.back() = evalBin(in.imm, st.back(), b);
      break;
    }
    case BcOp::UnOp:
      st.back() = in.imm == U_NEG ? fromNum(-toNumber(st.back())) : in.imm == U_BNOT ? fromNum((double)(~toInt32(st.back())))
                                                                                     : (isTruthy(st.back()) ? JS_FALSE : JS_TRUE);
      break;
    case BcOp::Jmp: pc = in.imm; break;
    case BcOp::JmpFalse:
      if (!isTruthy(pop()))
        pc = in.imm;
      break;
    case BcOp::JmpTrue:
      if (isTruthy(pop()))
        pc = in.imm;
      break;
    case BcOp::NewObj: {
      u32 n = (u32)fn->objLits[in.imm].size();
      JSVal o = js_new_obj(this, fn->id, in.imm, n ? &st[st.size() - n] : nullptr);
      st.resize(st.size() - n);
      st.push_back(o);
      break;
    }
    case BcOp::NewArr: {
      JSVal a = js_new_arr(this, in.imm, in.imm ? &st[st.size() - in.imm] : nullptr);
      st.resize(st.size() - in.imm);
      st.push_back(a);
      break;
    }
    case BcOp::NewTyped: st.back() = js_new_typed(this, in.imm, st.back()); break;
    case BcOp::GetProp: st.back() = getProp(st.back(), fn->propICs[in.imm].propId, &fn->propICs[in.imm]); break;
    case BcOp::SetProp: {
      JSVal v = pop();
      setProp(st.back(), fn->propICs[in.imm].propId, v, &fn->propICs[in.imm]);
      st.back() = v;
      break;
    }
    case BcOp::GetElem: {
      JSVal i = pop();
      st.back() = getElem(st.back(), i, &fn->elemICs[in.imm]);
      break;
    }
    case BcOp::SetElem: {
      JSVal v = pop(), i = pop();
      setElem(st.back(), i, v, &fn->elemICs[in.imm]);
      st.back() = v;
      break;
    }
    case BcOp::CallFunc: {
      JSVal r = runFunc(funcs[in.imm].get(), in.aux ? &st[st.size() - in.aux] : nullptr, in.aux);
      st.resize(st.size() - in.aux);
      st.push_back(r);
      break;
    }
    case BcOp::CallVal: {
      JSVal r = js_call_val(this, st[st.size() - in.imm - 1], in.imm, in.imm ? &st[st.size() - in.imm] : nullptr);
      st.resize(st.size() - in.imm - 1);
      st.push_back(r);
      break;
    }
    case BcOp::ArrPush: {
      JSVal v = pop();
      st.back() = js_arr_push(st.back(), v);
      break;
    }
    case BcOp::Math:
      if (in.imm <= M_FLOOR) {
        double x = toNumber(st.back());
        st.back() = fromNum(in.imm == M_SQRT ? std::sqrt(x) : in.imm == M_ABS ? std::fabs(x)
                                                                              : std::floor(x));
      } else {
        double b = toNumber(pop()), a = toNumber(st.back());
        st.back() = fromNum((std::isnan(a) || std::isnan(b)) ? std::nan("") : (in.imm == M_MIN ? std::fmin(a, b) : std::fmax(a, b)));
      }
      break;
    case BcOp::Log:
      js_console_log(this, in.imm, in.imm ? &st[st.size() - in.imm] : nullptr);
      st.resize(st.size() - in.imm);
      st.push_back(JS_UNDEF);
      break;
    case BcOp::Ret: return st.back();
    }
  }
  return JS_UNDEF;
}

// --- RIR SSA JIT Compiler (using librivr.a) ---

struct JitLower {
  JSRuntime& rt;
  IRModule& M;
  const std::vector<IRFunc*>& irFuncs;
  u32 h[14] = {};
  enum { H_GETP,
         H_SETP,
         H_GETE,
         H_SETE,
         H_BIN,
         H_TRUTHY,
         H_LOADG,
         H_STOREG,
         H_NEWO,
         H_NEWA,
         H_NEWT,
         H_PUSH,
         H_CALLV,
         H_LOG };

  static IRFunc* addIRFunc(IRModule& M, const char* name, u32 nparams, bool exp) {
    IRFunc* f = M.A.make<IRFunc>();
    f->name = strtab.intern(name);
    f->index = M.funcs.n;
    f->retTy = IT_W;
    f->retVal = true;
    f->exported = exp;
    for (u32 i = 0; i < nparams; i++)
      f->paramTy.push(IT_W);
    f->nparams = nparams;
    M.funcs.push(f);
    return f;
  }
  static Inst* kW(IRFunc* f, Block* b, i64 v) { return f->emitConstEnd(b, v, IT_W); }
  static Inst* kF(IRFunc* f, Block* b, double d) { return f->emitConstEnd(b, f64Bits(d), IT_F64); }
  static Inst* un(IRFunc* f, Block* b, Op op, u8 ty, Inst* a) { return f->emitEnd(b, op, ty, IRFunc::zeroLoc, a); }
  static Inst* bin(IRFunc* f, Block* b, Op op, u8 ty, Inst* a, Inst* y) { return f->emitEnd(b, op, ty, IRFunc::zeroLoc, a, y); }
  static Inst* ld(IRFunc* f, Block* b, Inst* p, u8 ty = IT_W, u8 sz = 8, bool sgn = false, u8 tc = TC_ANY) {
    Inst* l = un(f, b, Op::Load, ty, p);
    l->size = sz;
    l->sign = sgn;
    l->tc = tc;
    return l;
  }
  static void st(IRFunc* f, Block* b, Inst* p, Inst* v, u8 sz = 8, u8 tc = TC_ANY) {
    Inst* s = bin(f, b, Op::Store, IT_VOID, p, v);
    s->size = sz;
    s->tc = tc;
  }
  static Inst* callH(IRFunc* f, Block* b, u32 idx, std::initializer_list<Inst*> args) {
    Inst* c = f->emitEnd(b, Op::Call, IT_W);
    c->imm = idx;
    for (Inst* a : args)
      addArg(c, a);
    return c;
  }
  static Inst* isNumIR(IRFunc* f, Block* b, Inst* v) { return bin(f, b, Op::LtU, IT_W, v, kW(f, b, (i64)TAG_PRIM)); }
  static Inst* tagEq(IRFunc* f, Block* b, Inst* v, JSVal t) { return bin(f, b, Op::Eq, IT_W, bin(f, b, Op::And, IT_W, v, kW(f, b, (i64)TAG_MASK)), kW(f, b, (i64)t)); }
  static Inst* ptrOf(IRFunc* f, Block* b, Inst* v) { return bin(f, b, Op::And, IT_W, v, kW(f, b, (i64)PTR_MASK)); }
  static Inst* fToI(IRFunc* f, Block* b, Inst* x) {
    Inst* r = un(f, b, Op::FToI, IT_W, x);
    r->sign = true;
    return r;
  }
  static Inst* iToF(IRFunc* f, Block* b, Inst* x) {
    Inst* r = un(f, b, Op::IToF, IT_F64, x);
    r->sign = true;
    return r;
  }
  static Inst* ext32(IRFunc* f, Block* b, Op op, Inst* x) {
    Inst* r = un(f, b, op, IT_W, x);
    r->imm = 32;
    return r;
  }

  template <class F1, class F2>
  Inst* fastSlow(IRFunc* f, Block*& cur, Inst* cond, F1 fastFn, F2 slowFn) {
    Block *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
    irEmitCondBr(f, cur, cond, bF, bS, IRFunc::zeroLoc);
    Inst* rF = fastFn(bF);
    irEmitBr(f, bF, bM, IRFunc::zeroLoc);
    Inst* rS = slowFn(bS);
    irEmitBr(f, bS, bM, IRFunc::zeroLoc);
    cur = bM;
    Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
    addArg(phi, rF);
    addArg(phi, rS);
    return phi;
  }

  // Two-stage guard diamond (used for Hidden-class PropIC and TypedArray ElemIC fast paths).
  template <class G2Fn, class FFn, class SFn>
  Inst* guard2FastSlow(IRFunc* f, Block*& cur, Inst* g1, G2Fn g2Fn, FFn fastFn, SFn slowFn, bool hasPhi) {
    Block *b2 = f->newBlock(nullptr), *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
    irEmitCondBr(f, cur, g1, b2, bS, IRFunc::zeroLoc);
    irEmitCondBr(f, b2, g2Fn(b2), bF, bS, IRFunc::zeroLoc);
    Inst* rF = fastFn(bF);
    irEmitBr(f, bF, bM, IRFunc::zeroLoc);
    Inst* rS = slowFn(bS);
    irEmitBr(f, bS, bM, IRFunc::zeroLoc);
    cur = bM;
    if (!hasPhi)
      return rF;
    Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
    addArg(phi, rF);
    addArg(phi, rS);
    return phi;
  }

  static Inst* emitBinF64(IRFunc* f, Block* b, u32 sub, Inst* af, Inst* bf) {
    if (sub <= B_DIV)
      return bin(f, b, sub == B_ADD ? Op::FAdd : sub == B_SUB ? Op::FSub
                                             : sub == B_MUL   ? Op::FMul
                                                              : Op::FDiv,
                 IT_F64, af, bf);
    Inst *ai = fToI(f, b, af), *bi = fToI(f, b, bf), *r = nullptr;
    if (sub <= B_AND)
      r = ext32(f, b, Op::SExt, bin(f, b, sub == B_OR ? Op::Or : sub == B_XOR ? Op::Xor
                                                                              : Op::And,
                                    IT_W, ai, bi));
    else {
      Inst* sh = bin(f, b, Op::And, IT_W, bi, kW(f, b, 31));
      r = sub == B_USHR  ? bin(f, b, Op::ShrL, IT_W, ext32(f, b, Op::ZExt, ai), sh)
          : sub == B_SHR ? bin(f, b, Op::ShrA, IT_W, ext32(f, b, Op::SExt, ai), sh)
                         : ext32(f, b, Op::SExt, bin(f, b, Op::Shl, IT_W, ai, sh));
    }
    return iToF(f, b, r);
  }

  static Inst* emitMathF64(IRFunc* f, Block* b, u32 sub, Inst* a, Inst* y = nullptr) {
    if (sub <= M_FLOOR) {
      Inst* r = un(f, b, sub == M_SQRT ? Op::FSqrt : sub == M_ABS ? Op::FAbs
                                                                  : Op::FRound,
                   IT_F64, a);
      if (sub == M_FLOOR)
        r->imm = FR_FLOOR;
      return r;
    }
    Inst* r = bin(f, b, sub == M_MIN ? Op::FMin : Op::FMax, IT_F64, a, y);
    r->imm = FMM_IEEE;
    return r;
  }

  Inst* emitTruthy(IRFunc* f, Block*& cur, Inst* v, bool isBool) {
    if (isBool)
      return bin(f, cur, Op::Eq, IT_W, v, kW(f, cur, (i64)JS_TRUE));
    return fastSlow(f, cur, isNumIR(f, cur, v), [&](Block* b) {
                      Inst *d = un(f, b, Op::Bitcast, IT_F64, v), *z = kF(f, b, 0.0);
                      return bin(f, b, Op::Or, IT_W, bin(f, b, Op::FLt, IT_W, d, z), bin(f, b, Op::FLt, IT_W, z, d)); }, [&](Block* b) { return callH(f, b, h[H_TRUTHY], {v}); });
  }

  // Hoisted-bounds unboxed loop: RIR's loop vectorizer auto-vectorizes Float64Array kernels to AVX2 FMA!
  bool tryEmitUnboxedLoop(const JSFunc* jf, IRFunc* f, const ForLoopHint& lp, Block* pre, Block* genHdr, Block* endBlk,
                          const std::vector<Inst*>& localPtrs) {
    const auto& code = jf->code;
    std::unordered_map<u32, u32> taKind;
    std::vector<u32> liveIn, written;
    std::vector<bool> wrBefore(jf->nlocals), isIn(jf->nlocals), isWr(jf->nlocals);
    auto noteIn = [&](int loc) {
      if (loc >= 0 && (u32)loc != lp.ivLocal && !wrBefore[(u32)loc] && !isIn[(u32)loc]) {
        isIn[(u32)loc] = true;
        liveIn.push_back((u32)loc);
      }
    };
    std::vector<std::pair<int, bool>> sim;
    for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
      const BcInst& in = code[pc];
      if (in.op == BcOp::PushNum)
        sim.push_back({-1, false});
      else if (in.op == BcOp::Pop && !sim.empty())
        sim.pop_back();
      else if (in.op == BcOp::Dup && !sim.empty())
        sim.push_back(sim.back());
      else if (in.op == BcOp::LoadLocal)
        sim.push_back({(int)in.imm, in.imm == lp.ivLocal});
      else if (in.op == BcOp::StoreLocal && !sim.empty() && in.imm != lp.ivLocal && in.imm != lp.boundLocal) {
        noteIn(sim.back().first);
        sim.back() = {(int)in.imm, false};
        wrBefore[in.imm] = true;
        if (!isWr[in.imm]) {
          isWr[in.imm] = true;
          written.push_back(in.imm);
        }
      } else if ((in.op == BcOp::BinOp && in.imm <= B_USHR && in.imm != B_MOD) || (in.op == BcOp::Math && in.imm >= M_MIN)) {
        if (sim.size() < 2)
          return false;
        noteIn(sim.back().first);
        sim.pop_back();
        noteIn(sim.back().first);
        sim.back() = {-1, false};
      } else if ((in.op == BcOp::UnOp && in.imm != U_NOT) || (in.op == BcOp::Math && in.imm <= M_FLOOR)) {
        if (sim.empty())
          return false;
        noteIn(sim.back().first);
        sim.back() = {-1, false};
      } else if (in.op == BcOp::GetElem || in.op == BcOp::SetElem) {
        bool isSet = in.op == BcOp::SetElem;
        if (sim.size() < (isSet ? 3u : 2u))
          return false;
        if (isSet) {
          noteIn(sim.back().first);
          sim.pop_back();
        }
        auto idx = sim.back();
        sim.pop_back();
        auto arr = sim.back();
        u32 rawK = jf->elemICs[in.imm].kind;
        u32 k = rawK == IC_UNINIT ? TA_F64 : rawK;
        if (!idx.second || arr.first < 0 || arr.second || (k != TA_F64 && k != TA_I32))
          return false;
        if (taKind.count((u32)arr.first) && taKind[(u32)arr.first] != k)
          return false;
        taKind[(u32)arr.first] = k;
        sim.back() = {-1, false};
      } else
        return false;
    }
    if (!sim.empty())
      return false;
    for (auto& [loc, _] : taKind)
      if (isWr[loc] || isIn[loc])
        return false;

    Block* entry = f->blocks[0];
    auto mkSlot = [&]() {
      u32 s = f->slots.n;
      f->slots.push(Slot{8, 8});
      Inst* sp = f->emitAt(entry, entry->insts.n - 1, Op::Slot, IT_W);
      sp->imm = s;
      return sp;
    };
    Inst* ivSlot = mkSlot();
    std::unordered_map<u32, Inst*> numSlots, taData;
    for (u32 loc : liveIn)
      numSlots[loc] = mkSlot();
    for (u32 loc : written)
      if (!numSlots.count(loc))
        numSlots[loc] = mkSlot();

    Block* cur = pre;
    auto guard = [&](Inst* c) {
      Block* ok = f->newBlock(nullptr);
      irEmitCondBr(f, cur, c, ok, genHdr, IRFunc::zeroLoc);
      cur = ok;
    };
    Inst *ivB = ld(f, cur, localPtrs[lp.ivLocal]), *bnB = ld(f, cur, localPtrs[lp.boundLocal]);
    guard(bin(f, cur, Op::And, IT_W, isNumIR(f, cur, ivB), isNumIR(f, cur, bnB)));
    Inst *ivF = un(f, cur, Op::Bitcast, IT_F64, ivB), *bnF = un(f, cur, Op::Bitcast, IT_F64, bnB);
    Inst *ivI = fToI(f, cur, ivF), *bnI = fToI(f, cur, bnF);
    guard(bin(f, cur, Op::And, IT_W,
              bin(f, cur, Op::And, IT_W, bin(f, cur, Op::FEq, IT_W, iToF(f, cur, ivI), ivF), bin(f, cur, Op::FEq, IT_W, iToF(f, cur, bnI), bnF)),
              bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI)));
    for (auto& [loc, k] : taKind) {
      Inst* av = ld(f, cur, localPtrs[loc]);
      guard(tagEq(f, cur, av, TAG_TYPED));
      Inst* ap = ptrOf(f, cur, av);
      guard(bin(f, cur, Op::Eq, IT_W, ld(f, cur, ap, IT_W, 4, false, TC_INT + 2), kW(f, cur, k)));
      Inst* len = ld(f, cur, bin(f, cur, Op::Add, IT_W, ap, kW(f, cur, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_INT + 2);
      guard(bin(f, cur, Op::LeS, IT_W, bnI, len));
      taData[loc] = ld(f, cur, bin(f, cur, Op::Add, IT_W, ap, kW(f, cur, (i64)offsetof(JSTypedArray, data))), IT_W, 8, false, TC_INT + 3);
    }
    for (u32 loc : liveIn) {
      Inst* v = ld(f, cur, localPtrs[loc]);
      guard(isNumIR(f, cur, v));
      st(f, cur, numSlots[loc], un(f, cur, Op::Bitcast, IT_F64, v), 8, TC_FLOAT + 3);
    }
    st(f, cur, ivSlot, ivI);
    Block *fHdr = f->newBlock(nullptr), *fBody = f->newBlock(nullptr), *fExit = f->newBlock(nullptr);
    irEmitCondBr(f, cur, bin(f, cur, Op::LtS, IT_W, ivI, bnI), fHdr, endBlk, IRFunc::zeroLoc);

    Inst* iv = ld(f, fHdr, ivSlot);
    irEmitCondBr(f, fHdr, bin(f, fHdr, Op::LtS, IT_W, iv, bnI), fBody, fExit, IRFunc::zeroLoc);
    std::vector<std::pair<Inst*, int>> fst;
    auto asF = [&](std::pair<Inst*, int> it) { return it.first ? it.first : iToF(f, fBody, iv); };
    for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
      const BcInst& in = code[pc];
      if (in.op == BcOp::PushNum)
        fst.push_back({kF(f, fBody, jf->nums[in.imm]), -1});
      else if (in.op == BcOp::Pop)
        fst.pop_back();
      else if (in.op == BcOp::Dup)
        fst.push_back(fst.back());
      else if (in.op == BcOp::LoadLocal)
        fst.push_back(in.imm == lp.ivLocal   ? std::pair<Inst*, int>{nullptr, -1}
                      : taKind.count(in.imm) ? std::pair<Inst*, int>{nullptr, (int)in.imm}
                                             : std::pair<Inst*, int>{ld(f, fBody, numSlots[in.imm], IT_F64, 8, false, TC_FLOAT + 3), -1});
      else if (in.op == BcOp::StoreLocal) {
        Inst* v = asF(fst.back());
        st(f, fBody, numSlots[in.imm], v, 8, TC_FLOAT + 3);
        fst.back() = {v, -1};
      } else if (in.op == BcOp::BinOp) {
        Inst* b = asF(fst.back());
        fst.pop_back();
        fst.back() = {emitBinF64(f, fBody, in.imm, asF(fst.back()), b), -1};
      } else if (in.op == BcOp::UnOp) {
        Inst* a = asF(fst.back());
        fst.back() = {in.imm == U_NEG ? un(f, fBody, Op::FNeg, IT_F64, a) : iToF(f, fBody, ext32(f, fBody, Op::SExt, un(f, fBody, Op::Not, IT_W, fToI(f, fBody, a)))), -1};
      } else if (in.op == BcOp::Math) {
        if (in.imm <= M_FLOOR)
          fst.back() = {emitMathF64(f, fBody, in.imm, asF(fst.back())), -1};
        else {
          Inst* b = asF(fst.back());
          fst.pop_back();
          fst.back() = {emitMathF64(f, fBody, in.imm, asF(fst.back()), b), -1};
        }
      } else if (in.op == BcOp::GetElem || in.op == BcOp::SetElem) {
        bool isSet = in.op == BcOp::SetElem;
        Inst* val = isSet ? asF(fst.back()) : nullptr;
        if (isSet)
          fst.pop_back();
        fst.pop_back();
        u32 al = (u32)fst.back().second, k = taKind[al];
        Inst* addr = bin(f, fBody, Op::Add, IT_W, taData[al], bin(f, fBody, Op::Shl, IT_W, iv, kW(f, fBody, k == TA_F64 ? 3 : 2)));
        if (isSet) {
          if (k == TA_F64)
            st(f, fBody, addr, val, 8, TC_FLOAT + 3);
          else
            st(f, fBody, addr, fToI(f, fBody, val), 4, TC_INT + 2);
          fst.back() = {val, -1};
        } else
          fst.back() = {k == TA_F64 ? ld(f, fBody, addr, IT_F64, 8, false, TC_FLOAT + 3) : iToF(f, fBody, ld(f, fBody, addr, IT_W, 4, true, TC_INT + 2)), -1};
      }
    }
    st(f, fBody, ivSlot, bin(f, fBody, Op::Add, IT_W, iv, kW(f, fBody, 1)));
    irEmitBr(f, fBody, fHdr, IRFunc::zeroLoc);
    st(f, fExit, localPtrs[lp.ivLocal], un(f, fExit, Op::Bitcast, IT_W, iToF(f, fExit, ld(f, fExit, ivSlot))));
    for (u32 loc : written)
      st(f, fExit, localPtrs[loc], un(f, fExit, Op::Bitcast, IT_W, ld(f, fExit, numSlots[loc], IT_F64, 8, false, TC_FLOAT + 3)));
    irEmitBr(f, fExit, endBlk, IRFunc::zeroLoc);
    return true;
  }

  void lowerFunc(const JSFunc* jf, IRFunc* f) {
    const auto& code = jf->code;
    u32 n = (u32)code.size();
    std::vector<bool> leader(n, false);
    leader[0] = true;
    for (u32 pc = 0; pc < n; pc++) {
      BcOp op = code[pc].op;
      if (op == BcOp::Jmp || op == BcOp::JmpFalse || op == BcOp::JmpTrue) {
        if (code[pc].imm < n)
          leader[code[pc].imm] = true;
        if (pc + 1 < n)
          leader[pc + 1] = true;
      } else if (op == BcOp::Ret && pc + 1 < n)
        leader[pc + 1] = true;
    }
    std::unordered_map<u32, const ForLoopHint*> loopAt;
    for (const auto& lp : jf->loops) {
      loopAt[lp.headerPc] = &lp;
      leader[lp.headerPc] = leader[lp.endPc] = true;
    }

    std::vector<int> depth(n, -1);
    std::vector<u32> wl = {0};
    depth[0] = 0;
    int maxD = 0;
    auto pushSt = [&](u32 t, int d) {
      if (t < n && depth[t] < 0) {
        depth[t] = d;
        maxD = std::max(maxD, d);
        wl.push_back(t);
      }
    };
    while (!wl.empty()) {
      u32 pc = wl.back();
      wl.pop_back();
      int d = depth[pc];
      const BcInst& in = code[pc];
      if (in.op == BcOp::Jmp)
        pushSt(in.imm, d);
      else if (in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue) {
        pushSt(in.imm, d - 1);
        pushSt(pc + 1, d - 1);
      } else if (in.op != BcOp::Ret) {
        int del = (in.op <= BcOp::PushVal || in.op == BcOp::Dup || in.op == BcOp::LoadLocal || in.op == BcOp::LoadGlobal)                                                                               ? 1
                  : (in.op == BcOp::StoreLocal || in.op == BcOp::StoreGlobal || in.op == BcOp::UnOp || in.op == BcOp::NewTyped || in.op == BcOp::GetProp || (in.op == BcOp::Math && in.imm <= M_FLOOR)) ? 0
                  : in.op == BcOp::SetElem                                                                                                                                                              ? -2
                  : in.op == BcOp::NewObj                                                                                                                                                               ? 1 - (int)jf->objLits[in.imm].size()
                  : (in.op == BcOp::NewArr || in.op == BcOp::Log)                                                                                                                                       ? 1 - (int)in.imm
                  : in.op == BcOp::CallFunc                                                                                                                                                             ? 1 - (int)in.aux
                  : in.op == BcOp::CallVal                                                                                                                                                              ? -(int)in.imm
                                                                                                                                                                                                        : -1;
        pushSt(pc + 1, d + del);
      }
    }

    Block* b0 = f->newBlock(nullptr);
    auto mkSlot = [&](u32 bytes) {
      u32 s = f->slots.n;
      f->slots.push(Slot{bytes, 8});
      Inst* p = f->emitEnd(b0, Op::Slot, IT_W);
      p->imm = s;
      return p;
    };
    std::vector<Inst*> localPtrs(jf->nlocals), stackPtrs((size_t)maxD + 1);
    for (u32 i = 0; i < jf->nlocals; i++)
      localPtrs[i] = mkSlot(8);
    for (int i = 0; i <= maxD; i++)
      stackPtrs[(size_t)i] = mkSlot(8);
    u32 argN = 8;
    for (const auto& ol : jf->objLits)
      argN = std::max(argN, (u32)ol.size());
    for (const auto& bi : code)
      if (bi.op == BcOp::NewArr || bi.op == BcOp::CallVal || bi.op == BcOp::Log)
        argN = std::max(argN, bi.imm);
    Inst* argBuf = mkSlot(argN * 8);
    for (u32 i = 0; i < jf->nparams; i++) {
      Inst* a = f->emitEnd(b0, Op::Arg, IT_W);
      a->imm = i;
      st(f, b0, localPtrs[i], a);
    }
    Inst* uK = kW(f, b0, (i64)JS_UNDEF);
    for (u32 i = jf->nparams; i < jf->nlocals; i++)
      st(f, b0, localPtrs[i], uK);

    std::vector<Block*> bbAt(n, nullptr);
    std::unordered_map<u32, Block*> loopPre;
    for (u32 pc = 0; pc < n; pc++)
      if (leader[pc] && depth[pc] >= 0)
        bbAt[pc] = f->newBlock(nullptr);
    for (auto& [pc, lp] : loopAt)
      if (bbAt[pc] && bbAt[lp->endPc])
        loopPre[pc] = f->newBlock(nullptr);
    auto tgtFor = [&](u32 fromPc, u32 tgtPc) {
      auto it = loopPre.find(tgtPc);
      return (it != loopPre.end() && (fromPc < loopAt[tgtPc]->headerPc || fromPc >= loopAt[tgtPc]->endPc)) ? it->second : bbAt[tgtPc];
    };
    irEmitBr(f, b0, tgtFor(~0u, 0), IRFunc::zeroLoc);
    for (auto& [pc, preB] : loopPre)
      if (!tryEmitUnboxedLoop(jf, f, *loopAt[pc], preB, bbAt[pc], bbAt[loopAt[pc]->endPc], localPtrs))
        irEmitBr(f, preB, bbAt[pc], IRFunc::zeroLoc);

    for (u32 startPc = 0; startPc < n; startPc++) {
      if (!bbAt[startPc])
        continue;
      Block* cur = bbAt[startPc];
      std::vector<std::pair<Inst*, bool>> vst;
      for (int i = 0; i < depth[startPc]; i++)
        vst.push_back({ld(f, cur, stackPtrs[(size_t)i]), false});
      auto flush = [&]() {
        for (size_t i = 0; i < vst.size(); i++)
          st(f, cur, stackPtrs[i], vst[i].first);
      };
      auto spill = [&](u32 cnt) {
        for (u32 i = 0; i < cnt; i++)
          st(f, cur, bin(f, cur, Op::Add, IT_W, argBuf, kW(f, cur, (i64)i * 8)), vst[vst.size() - cnt + i].first);
        vst.resize(vst.size() - cnt);
      };
      auto rtC = [&](Block* b) { return kW(f, b, (i64)(uintptr_t)&rt); };
      u32 pc = startPc;
      bool term = false;
      for (; pc < n && (pc == startPc || !leader[pc]) && !term; pc++) {
        const BcInst& in = code[pc];
        switch (in.op) {
        case BcOp::PushNum: vst.push_back({kW(f, cur, (i64)fromNum(jf->nums[in.imm])), false}); break;
        case BcOp::PushVal: vst.push_back({kW(f, cur, (i64)jf->vals[in.imm]), jf->vals[in.imm] == JS_TRUE || jf->vals[in.imm] == JS_FALSE}); break;
        case BcOp::Pop: vst.pop_back(); break;
        case BcOp::Dup: vst.push_back(vst.back()); break;
        case BcOp::LoadLocal: vst.push_back({ld(f, cur, localPtrs[in.imm]), false}); break;
        case BcOp::StoreLocal: st(f, cur, localPtrs[in.imm], vst.back().first); break;
        case BcOp::LoadGlobal: vst.push_back({callH(f, cur, h[H_LOADG], {rtC(cur), kW(f, cur, in.imm)}), false}); break;
        case BcOp::StoreGlobal: vst.back() = {callH(f, cur, h[H_STOREG], {rtC(cur), kW(f, cur, in.imm), vst.back().first}), false}; break;
        case BcOp::BinOp: {
          Inst *b = vst.back().first, *a = (vst.pop_back(), vst.back().first);
          u32 sub = in.imm;
          if (sub == B_MOD) {
            vst.back() = {callH(f, cur, h[H_BIN], {rtC(cur), kW(f, cur, sub), a, b}), false};
            break;
          }
          bool isCmp = sub >= B_EQ;
          vst.back() = {fastSlow(f, cur, bin(f, cur, Op::And, IT_W, isNumIR(f, cur, a), isNumIR(f, cur, b)), [&](Block* bl) {
                                   Inst *af = un(f, bl, Op::Bitcast, IT_F64, a), *bf = un(f, bl, Op::Bitcast, IT_F64, b);
                                   if (!isCmp)
                                     return un(f, bl, Op::Bitcast, IT_W, emitBinF64(f, bl, sub, af, bf));
                                   Inst* c = (sub == B_EQ || sub == B_SEQ) ? bin(f, bl, Op::FEq, IT_W, af, bf)
                                             : (sub == B_NE || sub == B_SNE) ? bin(f, bl, Op::FNe, IT_W, af, bf)
                                             : (sub == B_LT) ? bin(f, bl, Op::FLt, IT_W, af, bf)
                                             : (sub == B_LE) ? bin(f, bl, Op::FLe, IT_W, af, bf)
                                             : (sub == B_GT) ? bin(f, bl, Op::FLt, IT_W, bf, af)
                                                             : bin(f, bl, Op::FLe, IT_W, bf, af);
                                   return f->emitEnd(bl, Op::Select, IT_W, IRFunc::zeroLoc, c, kW(f, bl, (i64)JS_TRUE), kW(f, bl, (i64)JS_FALSE)); }, [&](Block* bl) { return callH(f, bl, h[H_BIN], {rtC(bl), kW(f, bl, sub), a, b}); }), isCmp};
          break;
        }
        case BcOp::UnOp: {
          Inst* a = vst.back().first;
          if (in.imm == U_NOT) {
            Inst* t = emitTruthy(f, cur, a, vst.back().second);
            vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, t, kW(f, cur, (i64)JS_FALSE), kW(f, cur, (i64)JS_TRUE)), true};
          } else if (in.imm == U_NEG)
            vst.back() = {fastSlow(f, cur, isNumIR(f, cur, a), [&](Block* bl) { return un(f, bl, Op::Bitcast, IT_W, un(f, bl, Op::FNeg, IT_F64, un(f, bl, Op::Bitcast, IT_F64, a))); }, [&](Block* bl) { return callH(f, bl, h[H_BIN], {rtC(bl), kW(f, bl, B_SUB), kW(f, bl, (i64)fromNum(0.0)), a}); }), false};
          else
            vst.back() = {un(f, cur, Op::Bitcast, IT_W, iToF(f, cur, ext32(f, cur, Op::SExt, un(f, cur, Op::Not, IT_W, fToI(f, cur, un(f, cur, Op::Bitcast, IT_F64, a)))))), false};
          break;
        }
        // Hidden-class inline-cache (IC) property fast path: shapeId guard -> [slots + off*8], else JitSym fallback.
        case BcOp::GetProp:
        case BcOp::SetProp: {
          bool isSet = in.op == BcOp::SetProp;
          const PropIC& ic = jf->propICs[in.imm];
          Inst* val = isSet ? vst.back().first : nullptr;
          if (isSet)
            vst.pop_back();
          Inst* obj = vst.back().first;
          if (ic.shapeId != IC_UNINIT && ic.shapeId != IC_MEGA) {
            Inst* p = nullptr;
            vst.back() = {guard2FastSlow(
                              f, cur, tagEq(f, cur, obj, TAG_OBJ),
                              [&](Block* b) { p = ptrOf(f, b, obj); return bin(f, b, Op::Eq, IT_W, ld(f, b, p, IT_W, 4, false, TC_INT + 2), kW(f, b, ic.shapeId)); },
                              [&](Block* b) {
                                Inst* sp = ld(f, b, bin(f, b, Op::Add, IT_W, p, kW(f, b, (i64)offsetof(JSObject, slots))), IT_W, 8, false, TC_INT + 3);
                                Inst* addr = bin(f, b, Op::Add, IT_W, sp, kW(f, b, (i64)ic.slot * 8));
                                return isSet ? (st(f, b, addr, val), val) : ld(f, b, addr);
                              },
                              [&](Block* b) { return isSet ? callH(f, b, h[H_SETP], {rtC(b), obj, kW(f, b, ic.propId), val}) : callH(f, b, h[H_GETP], {rtC(b), obj, kW(f, b, ic.propId)}); },
                              !isSet),
                          false};
          } else
            vst.back() = {isSet ? callH(f, cur, h[H_SETP], {rtC(cur), obj, kW(f, cur, ic.propId), val}) : callH(f, cur, h[H_GETP], {rtC(cur), obj, kW(f, cur, ic.propId)}), false};
          break;
        }
        // TypedArray inline-cache element load/store with bounds check -> JitSym slow path.
        case BcOp::GetElem:
        case BcOp::SetElem: {
          bool isSet = in.op == BcOp::SetElem;
          u32 k = jf->elemICs[in.imm].kind;
          Inst* val = isSet ? vst.back().first : nullptr;
          if (isSet)
            vst.pop_back();
          Inst *idx = vst.back().first, *obj = (vst.pop_back(), vst.back().first);
          if (k == TA_F64 || k == TA_I32) {
            Inst *g1 = bin(f, cur, Op::And, IT_W, tagEq(f, cur, obj, TAG_TYPED), isNumIR(f, cur, idx)), *p = nullptr, *ii = nullptr;
            if (isSet)
              g1 = bin(f, cur, Op::And, IT_W, g1, isNumIR(f, cur, val));
            vst.back() = {guard2FastSlow(
                              f, cur, g1,
                              [&](Block* b) {
                                p = ptrOf(f, b, obj);
                                ii = fToI(f, b, un(f, b, Op::Bitcast, IT_F64, idx));
                                Inst* len = ld(f, b, bin(f, b, Op::Add, IT_W, p, kW(f, b, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_INT + 2);
                                return bin(f, b, Op::And, IT_W, bin(f, b, Op::Eq, IT_W, ld(f, b, p, IT_W, 4, false, TC_INT + 2), kW(f, b, k)), bin(f, b, Op::LtU, IT_W, ii, len));
                              },
                              [&](Block* b) {
                                Inst* dp = ld(f, b, bin(f, b, Op::Add, IT_W, p, kW(f, b, (i64)offsetof(JSTypedArray, data))), IT_W, 8, false, TC_INT + 3);
                                Inst* addr = bin(f, b, Op::Add, IT_W, dp, bin(f, b, Op::Shl, IT_W, ii, kW(f, b, k == TA_F64 ? 3 : 2)));
                                if (isSet) {
                                  if (k == TA_F64)
                                    st(f, b, addr, un(f, b, Op::Bitcast, IT_F64, val), 8, TC_FLOAT + 3);
                                  else
                                    st(f, b, addr, fToI(f, b, un(f, b, Op::Bitcast, IT_F64, val)), 4, TC_INT + 2);
                                  return val;
                                }
                                return un(f, b, Op::Bitcast, IT_W, k == TA_F64 ? ld(f, b, addr, IT_F64, 8, false, TC_FLOAT + 3) : iToF(f, b, ld(f, b, addr, IT_W, 4, true, TC_INT + 2)));
                              },
                              [&](Block* b) { return isSet ? callH(f, b, h[H_SETE], {rtC(b), obj, idx, val}) : callH(f, b, h[H_GETE], {rtC(b), obj, idx}); },
                              !isSet),
                          false};
          } else
            vst.back() = {isSet ? callH(f, cur, h[H_SETE], {rtC(cur), obj, idx, val}) : callH(f, cur, h[H_GETE], {rtC(cur), obj, idx}), false};
          break;
        }
        case BcOp::NewObj:
          spill((u32)jf->objLits[in.imm].size());
          vst.push_back({callH(f, cur, h[H_NEWO], {rtC(cur), kW(f, cur, jf->id), kW(f, cur, in.imm), argBuf}), false});
          break;
        case BcOp::NewArr:
          spill(in.imm);
          vst.push_back({callH(f, cur, h[H_NEWA], {rtC(cur), kW(f, cur, in.imm), argBuf}), false});
          break;
        case BcOp::NewTyped: vst.back() = {callH(f, cur, h[H_NEWT], {rtC(cur), kW(f, cur, in.imm), vst.back().first}), false}; break;
        case BcOp::ArrPush: {
          Inst* v = vst.back().first;
          vst.pop_back();
          vst.back() = {callH(f, cur, h[H_PUSH], {vst.back().first, v}), false};
          break;
        }
        case BcOp::Math:
          if (in.imm <= M_FLOOR)
            vst.back() = {un(f, cur, Op::Bitcast, IT_W, emitMathF64(f, cur, in.imm, un(f, cur, Op::Bitcast, IT_F64, vst.back().first))), false};
          else {
            Inst *b = un(f, cur, Op::Bitcast, IT_F64, vst.back().first), *a = (vst.pop_back(), un(f, cur, Op::Bitcast, IT_F64, vst.back().first));
            vst.back() = {un(f, cur, Op::Bitcast, IT_W, emitMathF64(f, cur, in.imm, a, b)), false};
          }
          break;
        case BcOp::Log:
          spill(in.imm);
          vst.push_back({callH(f, cur, h[H_LOG], {rtC(cur), kW(f, cur, in.imm), argBuf}), false});
          break;
        case BcOp::CallFunc: {
          u32 want = rt.funcs[in.imm]->nparams;
          Inst* c = f->emitEnd(cur, Op::Call, IT_W);
          c->imm = irFuncs[in.imm]->index;
          for (u32 i = 0; i < want; i++)
            addArg(c, i < in.aux ? vst[vst.size() - in.aux + i].first : kW(f, cur, (i64)JS_UNDEF));
          vst.resize(vst.size() - in.aux);
          vst.push_back({c, false});
          break;
        }
        case BcOp::CallVal:
          spill(in.imm);
          vst.back() = {callH(f, cur, h[H_CALLV], {rtC(cur), vst.back().first, kW(f, cur, in.imm), argBuf}), false};
          break;
        case BcOp::Jmp:
          flush();
          irEmitBr(f, cur, tgtFor(pc, in.imm), IRFunc::zeroLoc);
          term = true;
          break;
        case BcOp::JmpFalse:
        case BcOp::JmpTrue: {
          auto cv = vst.back();
          vst.pop_back();
          Inst* cond = emitTruthy(f, cur, cv.first, cv.second);
          flush();
          Block *bT = tgtFor(pc, in.op == BcOp::JmpTrue ? in.imm : pc + 1), *bF = tgtFor(pc, in.op == BcOp::JmpTrue ? pc + 1 : in.imm);
          if (bT == bF)
            irEmitBr(f, cur, bT, IRFunc::zeroLoc);
          else
            irEmitCondBr(f, cur, cond, bT, bF, IRFunc::zeroLoc);
          term = true;
          break;
        }
        case BcOp::Ret:
          f->emitEnd(cur, Op::Ret, IT_VOID, IRFunc::zeroLoc, vst.back().first);
          term = true;
          break;
        }
      }
      if (!term && pc < n && bbAt[pc]) {
        flush();
        irEmitBr(f, cur, tgtFor(pc - 1, pc), IRFunc::zeroLoc);
      }
    }
  }
};

bool JSRuntime::compileAllJit() {
  const char* host = hostTarget();
  Target* T = host ? targetByName(host) : nullptr;
  if (!T)
    return false;
  enableHostExts(*T, true);
  IRModule M;
  M.wordBits = T->wordBits();
  M.ptrBits = T->ptrBits();
  M.bigEndian = T->bigEndian;
  M.cc = T->cc;
  std::vector<IRFunc*> irFuncs(funcs.size());
  for (size_t i = 0; i < funcs.size(); i++)
    irFuncs[i] = JitLower::addIRFunc(M, ("js_" + funcs[i]->name + "_" + std::to_string(i)).c_str(), funcs[i]->nparams, true);
  JitLower jl{*this, M, irFuncs};
  static const struct {
    const char* name;
    u32 np;
    void* fn;
  } specs[] = {
      {"js_getprop", 3, (void*)&js_getprop}, {"js_setprop", 4, (void*)&js_setprop}, {"js_getelem", 3, (void*)&js_getelem}, {"js_setelem", 4, (void*)&js_setelem}, {"js_binop", 4, (void*)&js_binop}, {"js_truthy", 1, (void*)&js_truthy}, {"js_load_global", 2, (void*)&js_load_global}, {"js_store_global", 3, (void*)&js_store_global}, {"js_new_obj", 4, (void*)&js_new_obj}, {"js_new_arr", 3, (void*)&js_new_arr}, {"js_new_typed", 3, (void*)&js_new_typed}, {"js_arr_push", 2, (void*)&js_arr_push}, {"js_call_val", 4, (void*)&js_call_val}, {"js_console_log", 3, (void*)&js_console_log}};
  Vec<JitSym> syms;
  for (u32 i = 0; i < countof(specs); i++) {
    jl.h[i] = JitLower::addIRFunc(M, specs[i].name, specs[i].np, false)->index;
    syms.push(JitSym{specs[i].name, specs[i].fn});
  }
  for (size_t i = 0; i < funcs.size(); i++)
    jl.lowerFunc(funcs[i].get(), irFuncs[i]);
  CompileOptions opt;
  opt.optLevel = 2;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  auto bundle = std::make_unique<JitBundle>();
  StrBuf err;
  if (!jitCompileIR(M, *T, opt, bundle->img, bundle->obj, &err, &syms)) {
    fprintf(stderr, "jsjit: RIR JIT compile failed: %s\n", err.c_str());
    return false;
  }
  for (size_t i = 0; i < funcs.size(); i++)
    funcs[i]->jitEntry = bundle->img.lookup(bundle->obj, ("js_" + funcs[i]->name + "_" + std::to_string(i)).c_str());
  jitBundles.push_back(std::move(bundle));
  return jitCompiled = true;
}

// --- Built-in Verification Suite & Benchmark ---

static const char* kBenchScript = R"JS(
function fib(n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}
function saxpy(a, x, y, n) {
  for (let i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
function dot(a, b, n) {
  let s = 0.0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}
function bench_vec(n, reps) {
  let x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) { x[i] = (i & 63) * 0.25; y[i] = (i & 31) * 0.5; }
  for (let r = 0; r < reps; r++) saxpy(1.5, x, y, n);
  return dot(x, y, n);
}
function step(p, n) {
  for (let i = 0; i < n; i++) { p.x += p.vx; p.y += p.vy; }
  return p.x + p.y;
}
function bench_obj(n) {
  let p = { x: 0.0, y: 0.0, vx: 1.5, vy: 2.25 };
  return step(p, n);
}
function test_poly() {
  let p1 = { x: 1.0, y: 2.0, vx: 0.5, vy: 1.5 };
  let p2 = { tag: 99, vy: 3.0, y: 10.0, vx: 2.0, x: 5.0 };
  let r1 = step(p1, 100), r2 = step(p2, 100);
  p2.z = r1 + r2;
  return p2.z;
}
function sieve_hash(n) {
  let flags = new Int32Array(n), primes = [];
  for (let i = 2; i * i < n; i++)
    if (flags[i] === 0)
      for (let j = i * i; j < n; j += i) flags[j] = 1;
  let h = 2166136261;
  for (let i = 2; i < n; i++)
    if (flags[i] === 0) {
      primes.push(i);
      h = (((h ^ i) & 16777215) * 31 + (i << 3) ^ (h >>> 5)) >>> 0;
    }
  return (primes.length > 0 && (h !== 0 || false)) ? (primes.length + (h & 65535)) : -1;
}
function test_lang() {
  let sum = 0, i = 0;
  while (i < 20) {
    i++;
    if (i === 5) continue;
    if (i === 15) break;
    sum += i;
  }
  let a = [10, 20, 30];
  a.push(40);
  let m = Math.floor(Math.sqrt(81.0) + Math.abs(-3.5) + Math.min(7, 4) + Math.max(2, 9));
  let o = { k: 12 };
  o["k"] = o.k * 2;
  return sum + a.length + a[3] + m + o.k + (~0);
}
)JS";

static double nowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int runSelfTestBench(bool dumpIr) {
  JSRuntime rt;
  rt.verifyIr = true;
  rt.dumpIr = dumpIr;
  Parser parser(rt, kBenchScript);
  rt.runFunc(parser.parseProgram(kBenchScript), nullptr, 0);
  auto findFn = [&](const char* name) -> JSFunc* {
    for (auto& f : rt.funcs)
      if (f->name == name)
        return f.get();
    return nullptr;
  };
  struct Case {
    const char* name;
    JSFunc* fn;
    JSVal args[2];
    u32 argc;
    JSVal iRes = 0, jRes = 0;
    double iMs = 0, jMs = 0;
  };
  Case cases[] = {
      {"fib(30)", findFn("fib"), {fromNum(30), 0}, 1},
      {"Float64Array saxpy+dot (65536x80)", findFn("bench_vec"), {fromNum(65536), fromNum(80)}, 2},
      {"Hidden-class step(p, 1000000)", findFn("bench_obj"), {fromNum(1000000), 0}, 1},
      {"Int32Array sieve+hash (100000)", findFn("sieve_hash"), {fromNum(100000), 0}, 1},
  };
  JSFunc *fPoly = findFn("test_poly"), *fLang = findFn("test_lang");

  for (auto& c : cases) {
    double t0 = nowMs();
    c.iRes = rt.runFunc(c.fn, c.args, c.argc);
    c.iMs = nowMs() - t0;
  }
  if (!rt.compileAllJit())
    return 1;
  JSVal polyI = rt.runFunc(fPoly, nullptr, 0), langI = rt.runFunc(fLang, nullptr, 0);

  rt.jitEnabled = true;
  bool ok = true;
  u64 objSlow = 0;
  for (size_t i = 0; i < countof(cases); i++) {
    u64 s0 = rt.icSlowHits;
    double t0 = nowMs();
    cases[i].jRes = rt.runFunc(cases[i].fn, cases[i].args, cases[i].argc);
    cases[i].jMs = nowMs() - t0;
    if (i == 2)
      objSlow = rt.icSlowHits - s0;
    if (cases[i].iRes != cases[i].jRes) {
      fprintf(stderr, "FAIL %s: interp=%s jit=%s\n", cases[i].name, rt.toString(cases[i].iRes).c_str(), rt.toString(cases[i].jRes).c_str());
      ok = false;
    }
  }
  u64 sPoly0 = rt.icSlowHits;
  JSVal polyJ = rt.runFunc(fPoly, nullptr, 0);
  u64 polySlow = rt.icSlowHits - sPoly0;
  JSVal langJ = rt.runFunc(fLang, nullptr, 0);
  if (polyI != polyJ || langI != langJ || objSlow != 0 || polySlow == 0) {
    fprintf(stderr, "FAIL verify: poly=%d lang=%d monoSlow=%llu polySlow=%llu\n",
            polyI == polyJ, langI == langJ, (unsigned long long)objSlow, (unsigned long long)polySlow);
    ok = false;
  }

  printf("jsjit (RIR SSA JIT on %s, -O2, --verify-ir)\n", hostTarget());
  printf("%-36s %10s %10s %9s  %s\n", "Benchmark", "Interp ms", "JIT ms", "Speedup", "Result");
  printf("--------------------------------------------------------------------------------\n");
  for (const auto& c : cases)
    printf("%-36s %10.2f %10.2f %8.1fx  %s\n", c.name, c.iMs, c.jMs, c.jMs > 1e-6 ? c.iMs / c.jMs : 0.0, rt.toString(c.jRes).c_str());
  printf("Polymorphic shape-miss fallback: %s (mono slow=%llu, poly slow=%llu, res=%s)\n",
         polyI == polyJ ? "OK" : "FAIL", (unsigned long long)objSlow, (unsigned long long)polySlow, rt.toString(polyJ).c_str());
  printf("Language features (while/break/continue/Math/Array/Obj): %s (res=%s)\n",
         langI == langJ ? "OK" : "FAIL", rt.toString(langJ).c_str());
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  bool forceInterp = false, forceJit = false, dumpIr = false, verifyIr = false;
  const char* file = nullptr;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--interp")
      forceInterp = true;
    else if (a == "--jit")
      forceJit = true;
    else if (a == "--dump-ir")
      dumpIr = true;
    else if (a == "--verify-ir")
      verifyIr = true;
    else if (a == "--bench" || a == "--test")
      file = nullptr;
    else if (a == "-h" || a == "--help")
      return printf("usage: jsjit [--bench|--test] [--interp|--jit] [--dump-ir] [--verify-ir] [file.js]\n"), 0;
    else
      file = argv[i];
  }
  if (!file)
    return runSelfTestBench(dumpIr);
  std::ifstream ifs(file);
  if (!ifs)
    return fprintf(stderr, "jsjit: cannot open '%s'\n", file), 1;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  std::string src = ss.str();
  JSRuntime rt;
  rt.verifyIr = verifyIr;
  rt.dumpIr = dumpIr;
  rt.jitEnabled = !forceInterp;
  Parser parser(rt, src);
  JSFunc* mainFn = parser.parseProgram(src);
  if ((forceJit || dumpIr) && !rt.compileAllJit())
    return 1;
  rt.runFunc(mainFn, nullptr, 0);
  return 0;
}
