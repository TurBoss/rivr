// rivr - Lua 5.x subset bytecode VM and RIR SSA JIT prototype
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// ── NaN-boxed 64-bit LuaVal ─────────────────────────────────────────────────
// IEEE-754 doubles (including +/-inf and canonical quiet NaNs) satisfy v < TAG_NIL.
static constexpr u64 QNAN = 0xfff8000000000000ull, TAG_MASK = 0xffff000000000000ull, PAYLOAD = 0x0000ffffffffffffull;
static constexpr u64 TAG_NIL = 0xfff9000000000000ull, TAG_BOOL = 0xfffa000000000000ull, TAG_TBL = 0xfffb000000000000ull;
static constexpr u64 TAG_STR = 0xfffc000000000000ull, TAG_FUNC = 0xfffd000000000000ull, TAG_CFUNC = 0xfffe000000000000ull;

struct LuaTable;
struct LuaString;
struct LuaFunc;
struct VM;

static inline bool isNum(u64 v) { return v < TAG_NIL; }
static inline bool isNil(u64 v) { return v == TAG_NIL; }
static inline bool isBool(u64 v) { return (v & TAG_MASK) == TAG_BOOL; }
static inline bool isTbl(u64 v) { return (v & TAG_MASK) == TAG_TBL; }
static inline bool isStr(u64 v) { return (v & TAG_MASK) == TAG_STR; }
static inline bool isFunc(u64 v) { return (v & TAG_MASK) == TAG_FUNC; }
static inline bool isCFunc(u64 v) { return (v & TAG_MASK) == TAG_CFUNC; }
static inline bool isTruthy(u64 v) { return v != TAG_NIL && v != TAG_BOOL; }
static inline u64 valNum(double d) {
  u64 u = 0;
  std::memcpy(&u, &d, 8);
  return u >= TAG_NIL ? QNAN : u;
}
static inline double asNum(u64 v) {
  double d = 0;
  std::memcpy(&d, &v, 8);
  return d;
}
static inline u64 valBool(bool b) { return TAG_BOOL | (u64)b; }
static inline u64 valTbl(LuaTable* t) { return TAG_TBL | ((u64)(uintptr_t)t & PAYLOAD); }
static inline u64 valStr(LuaString* s) { return TAG_STR | ((u64)(uintptr_t)s & PAYLOAD); }
static inline u64 valFunc(LuaFunc* f) { return TAG_FUNC | ((u64)(uintptr_t)f & PAYLOAD); }
static inline u64 valCFunc(u64 id) { return TAG_CFUNC | (id & PAYLOAD); }
static inline LuaTable* asTbl(u64 v) { return (LuaTable*)(uintptr_t)(v & PAYLOAD); }
static inline LuaString* asStr(u64 v) { return (LuaString*)(uintptr_t)(v & PAYLOAD); }
static inline LuaFunc* asFunc(u64 v) { return (LuaFunc*)(uintptr_t)(v & PAYLOAD); }
static inline u64 asCFunc(u64 v) { return v & PAYLOAD; }
static inline bool luaEq(u64 a, u64 b) { return (isNum(a) && isNum(b)) ? asNum(a) == asNum(b) : a == b; }
static inline double luaMod(double a, double b) { return a - std::floor(a / b) * b; }

struct LuaString {
  std::string s;
};
struct TableHdr {
  double* numArr = nullptr;  // fast contiguous 1-based double array [0..numLen-1]
  i64 numLen = 0, numCap = 0;
};
struct LuaTable : TableHdr {
  bool numMode = true;
  std::vector<u64> arr;
  std::unordered_map<std::string, u64> strMap;
  std::unordered_map<i64, u64> intMap;

  ~LuaTable() { std::free(numArr); }
  void demote() {
    if (!numMode)
      return;
    arr.resize((size_t)numLen);
    for (i64 i = 0; i < numLen; i++)
      arr[(size_t)i] = valNum(numArr[i]);
    std::free(numArr);
    numArr = nullptr;
    numLen = numCap = 0;
    numMode = false;
  }
  void pushNum(double d) {
    if (numLen == numCap) {
      numCap = numCap ? numCap * 2 : 16;
      numArr = (double*)std::realloc(numArr, (size_t)numCap * sizeof(double));
    }
    numArr[numLen++] = d;
  }
  u64 get(u64 key) const {
    if (isNum(key)) {
      double d = asNum(key);
      i64 k = (i64)d;
      if ((double)k != d)
        return TAG_NIL;
      if (numMode && k >= 1 && k <= numLen)
        return valNum(numArr[k - 1]);
      if (!numMode && k >= 1 && (size_t)k <= arr.size())
        return arr[(size_t)(k - 1)];
      auto it = intMap.find(k);
      return it != intMap.end() ? it->second : TAG_NIL;
    }
    if (isStr(key)) {
      auto it = strMap.find(asStr(key)->s);
      return it != strMap.end() ? it->second : TAG_NIL;
    }
    return TAG_NIL;
  }
  void set(u64 key, u64 val) {
    if (isNum(key)) {
      double d = asNum(key);
      i64 k = (i64)d;
      if ((double)k != d)
        return;
      if (numMode && k >= 1 && k <= numLen + 1) {
        if (isNum(val)) {
          if (k == numLen + 1) {
            pushNum(asNum(val));
            for (auto it = intMap.find(numLen + 1); it != intMap.end() && isNum(it->second); it = intMap.find(numLen + 1)) {
              pushNum(asNum(it->second));
              intMap.erase(it);
            }
          } else
            numArr[k - 1] = asNum(val);
          return;
        }
        demote();
      }
      if (!numMode && k >= 1 && (size_t)k <= arr.size() + 1) {
        if ((size_t)k == arr.size() + 1)
          arr.push_back(val);
        else
          arr[(size_t)(k - 1)] = val;
        return;
      }
      if (val == TAG_NIL)
        intMap.erase(k);
      else
        intMap[k] = val;
    } else if (isStr(key)) {
      if (val == TAG_NIL)
        strMap.erase(asStr(key)->s);
      else
        strMap[asStr(key)->s] = val;
    }
  }
  i64 length() const {
    if (numMode)
      return numLen;
    i64 n = 0;
    while ((size_t)n < arr.size() && arr[(size_t)n] != TAG_NIL)
      n++;
    while (intMap.count(n + 1))
      n++;
    return n;
  }
};

// ── Bytecode & VM Runtime ───────────────────────────────────────────────────
enum BcOp : u8 {
  OP_LOADK,
  OP_MOVE,
  OP_GETGLOBAL,
  OP_SETGLOBAL,
  OP_NEWTABLE,
  OP_GETTABLE,
  OP_SETTABLE,
  OP_LEN,
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_DIV,
  OP_MOD,
  OP_CONCAT,
  OP_NEG,
  OP_NOT,
  OP_EQ,
  OP_NE,
  OP_LT,
  OP_LE,
  OP_JMP,
  OP_JMPF,
  OP_JMPT,
  OP_FORPREP,
  OP_FORLOOP,
  OP_CALL,
  OP_INTRIN,
  OP_RET,
};
enum IntrinId : u8 { IN_SQRT,
                     IN_ABS,
                     IN_FLOOR,
                     IN_MIN,
                     IN_MAX };
enum CFuncId : u64 { CF_PRINT = 1,
                     CF_SQRT,
                     CF_ABS,
                     CF_FLOOR,
                     CF_MIN,
                     CF_MAX };

struct BC {
  u8 op = 0, a = 0;
  u16 b = 0;
  i32 c = 0;
};
using JitEntryFn = u64 (*)(VM*, u64*, u64);

struct LuaFunc {
  std::string name;
  u32 nparams = 0, nregs = 0, callCount = 0;
  std::vector<BC> code;
  std::vector<u64> consts;
  bool jitTried = false, isNumeric = false;
  JitEntryFn jitEntry = nullptr;
};

struct VM {
  std::vector<std::unique_ptr<LuaTable>> tables;
  std::vector<std::unique_ptr<LuaString>> strings;
  std::vector<std::unique_ptr<LuaFunc>> funcs;
  std::unordered_map<std::string, LuaString*> internStr;
  std::unordered_map<std::string, u32> globalIdx;
  std::deque<u64> globalVals;
  std::vector<std::unique_ptr<JitImage>> jitImages;
  Target* target = nullptr;
  bool interpOnly = false, forceJit = false, dumpIr = false, verifyIr = false, silentPrint = false;
  u32 jitThreshold = 8, jitCompiled = 0;

  VM() {
    globalVals[internGlobal("print")] = valCFunc(CF_PRINT);
    LuaTable* m = makeTable();
    m->set(valStr(makeStr("sqrt")), valCFunc(CF_SQRT));
    m->set(valStr(makeStr("abs")), valCFunc(CF_ABS));
    m->set(valStr(makeStr("floor")), valCFunc(CF_FLOOR));
    m->set(valStr(makeStr("min")), valCFunc(CF_MIN));
    m->set(valStr(makeStr("max")), valCFunc(CF_MAX));
    globalVals[internGlobal("math")] = valTbl(m);
    if (const char* host = hostTarget())
      if ((target = targetByName(host)))
        enableHostExts(*target, true);
  }
  LuaString* makeStr(const std::string& s) {
    if (auto it = internStr.find(s); it != internStr.end())
      return it->second;
    strings.push_back(std::make_unique<LuaString>(LuaString{s}));
    return internStr[s] = strings.back().get();
  }
  LuaTable* makeTable() {
    tables.push_back(std::make_unique<LuaTable>());
    return tables.back().get();
  }
  LuaFunc* makeFunc(const std::string& name) {
    funcs.push_back(std::make_unique<LuaFunc>());
    funcs.back()->name = name;
    return funcs.back().get();
  }
  u32 internGlobal(const std::string& name) {
    if (auto it = globalIdx.find(name); it != globalIdx.end())
      return it->second;
    u32 id = (u32)globalVals.size();
    globalIdx[name] = id;
    globalVals.push_back(TAG_NIL);
    return id;
  }
  std::string toString(u64 v) const {
    if (isNum(v)) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.14g", asNum(v));
      return buf;
    }
    if (isNil(v))
      return "nil";
    if (isBool(v))
      return (v & 1) ? "true" : "false";
    if (isStr(v))
      return asStr(v)->s;
    return isTbl(v) ? "table" : isFunc(v) ? "function:" + asFunc(v)->name
                                          : "cfunction";
  }
  u64 callCFunc(u64 id, const u64* args, u64 nargs) {
    if (id == CF_PRINT) {
      if (!silentPrint) {
        for (u64 i = 0; i < nargs; i++)
          std::printf("%s%s", i ? "\t" : "", toString(args[i]).c_str());
        std::printf("\n");
      }
      return TAG_NIL;
    }
    if (!nargs || !isNum(args[0]))
      return TAG_NIL;
    double r = asNum(args[0]);
    if (id == CF_SQRT)
      return valNum(std::sqrt(r));
    if (id == CF_ABS)
      return valNum(std::fabs(r));
    if (id == CF_FLOOR)
      return valNum(std::floor(r));
    for (u64 i = 1; i < nargs; i++)
      if (isNum(args[i]) && (id == CF_MIN ? asNum(args[i]) < r : asNum(args[i]) > r))
        r = asNum(args[i]);
    return valNum(r);
  }
  u64 call(u64 callee, u64* args, u64 nargs);
  u64 execInterp(LuaFunc* fn, const u64* args, u64 nargs);
  void jitCompile(LuaFunc* root);
};

// ── Lexer ───────────────────────────────────────────────────────────────────
enum TokKind : u8 {
  TK_EOF,
  TK_NUM,
  TK_STR,
  TK_IDENT,
  TK_AND,
  TK_BREAK,
  TK_DO,
  TK_ELSE,
  TK_ELSEIF,
  TK_END,
  TK_FALSE,
  TK_FOR,
  TK_FUNCTION,
  TK_IF,
  TK_LOCAL,
  TK_NIL,
  TK_NOT,
  TK_OR,
  TK_REPEAT,
  TK_RETURN,
  TK_THEN,
  TK_TRUE,
  TK_UNTIL,
  TK_WHILE,
  TK_EQ,
  TK_NE,
  TK_LE,
  TK_GE,
  TK_CONCAT,
  TK_PLUS = '+',
  TK_MINUS = '-',
  TK_STAR = '*',
  TK_SLASH = '/',
  TK_MOD = '%',
  TK_HASH = '#',
  TK_LT = '<',
  TK_GT = '>',
  TK_ASSIGN = '=',
  TK_LPAREN = '(',
  TK_RPAREN = ')',
  TK_LBRACE = '{',
  TK_RBRACE = '}',
  TK_LBRACK = '[',
  TK_RBRACK = ']',
  TK_COMMA = ',',
  TK_DOT = '.',
  TK_SEMI = ';',
};

struct Lexer {
  const char* src;
  size_t pos = 0, len = 0;
  u32 line = 1;
  TokKind tok = TK_EOF;
  double num = 0;
  std::string text;

  Lexer(const char* s, size_t n) : src(s), len(n) { next(); }
  static bool isId0(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
  static bool isDig(char c) { return c >= '0' && c <= '9'; }

  void next() {
    while (pos < len) {
      char c = src[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        line += (c == '\n');
        pos++;
      } else if (c == '-' && pos + 1 < len && src[pos + 1] == '-') {
        pos += 2;
        if (pos + 1 < len && src[pos] == '[' && src[pos + 1] == '[') {
          for (pos += 2; pos + 1 < len && !(src[pos] == ']' && src[pos + 1] == ']'); pos++)
            line += (src[pos] == '\n');
          pos += (pos + 1 < len) ? 2 : 0;
        } else
          while (pos < len && src[pos] != '\n')
            pos++;
      } else
        break;
    }
    if (pos >= len) {
      tok = TK_EOF;
      return;
    }
    char c = src[pos];
    if (isDig(c) || (c == '.' && pos + 1 < len && isDig(src[pos + 1]))) {
      char* end = nullptr;
      num = std::strtod(src + pos, &end);
      pos = (size_t)(end - src);
      tok = TK_NUM;
      return;
    }
    if (c == '"' || c == '\'') {
      pos++;
      text.clear();
      while (pos < len && src[pos] != c)
        if (src[pos] == '\\' && pos + 1 < len) {
          char e = src[++pos];
          text.push_back(e == 'n' ? '\n' : e == 't' ? '\t'
                                       : e == 'r'   ? '\r'
                                                    : e);
          pos++;
        } else
          text.push_back(src[pos++]);
      pos += (pos < len);
      tok = TK_STR;
      return;
    }
    if (isId0(c)) {
      size_t s = pos;
      while (pos < len && (isId0(src[pos]) || isDig(src[pos])))
        pos++;
      text.assign(src + s, pos - s);
      static const struct {
        const char* k;
        TokKind t;
      } kws[] = {
          {"and", TK_AND},
          {"break", TK_BREAK},
          {"do", TK_DO},
          {"else", TK_ELSE},
          {"elseif", TK_ELSEIF},
          {"end", TK_END},
          {"false", TK_FALSE},
          {"for", TK_FOR},
          {"function", TK_FUNCTION},
          {"if", TK_IF},
          {"local", TK_LOCAL},
          {"nil", TK_NIL},
          {"not", TK_NOT},
          {"or", TK_OR},
          {"repeat", TK_REPEAT},
          {"return", TK_RETURN},
          {"then", TK_THEN},
          {"true", TK_TRUE},
          {"until", TK_UNTIL},
          {"while", TK_WHILE},
      };
      tok = TK_IDENT;
      for (auto& kw : kws)
        if (text == kw.k) {
          tok = kw.t;
          break;
        }
      return;
    }
    if (pos + 1 < len) {
      char n = src[pos + 1];
      TokKind two = (c == '=' && n == '=') ? TK_EQ : (c == '~' && n == '=') ? TK_NE
                                                 : (c == '<' && n == '=')   ? TK_LE
                                                 : (c == '>' && n == '=')   ? TK_GE
                                                 : (c == '.' && n == '.')   ? TK_CONCAT
                                                                            : TK_EOF;
      if (two != TK_EOF) {
        pos += 2;
        tok = two;
        return;
      }
    }
    tok = (TokKind)(u8)src[pos++];
  }
};

// ── Recursive-Descent Parser & Bytecode Compiler ────────────────────────────
struct Parser {
  VM& vm;
  Lexer lex;
  bool ok = true;
  std::string error;
  std::unordered_map<std::string, u64> fileLocalFuncs;
  struct Local {
    std::string name;
    u32 reg, scope;
  };
  struct FnCtx {
    LuaFunc* fn = nullptr;
    FnCtx* parent = nullptr;
    std::vector<Local> locals;
    std::vector<std::vector<u32>> breaks;
    u32 freeReg = 0, scope = 0;
  };
  struct LVal {
    enum Kind : u8 { REG,
                     GLOBAL,
                     INDEX } kind = REG;
    u32 reg = 0, keyReg = 0;
  };
  FnCtx* cur = nullptr;

  Parser(VM& v, const char* s, size_t n) : vm(v), lex(s, n) {}
  void fail(const std::string& msg) {
    if (ok) {
      ok = false;
      error = "line " + std::to_string(lex.line) + ": " + msg;
    }
  }
  bool accept(TokKind k) {
    if (lex.tok != k)
      return false;
    lex.next();
    return true;
  }
  void expect(TokKind k, const char* what) {
    if (!accept(k))
      fail(std::string("expected ") + what);
  }
  u32 allocReg() {
    u32 r = cur->freeReg++;
    if (cur->freeReg > cur->fn->nregs)
      cur->fn->nregs = cur->freeReg;
    return r;
  }
  u16 addConst(u64 v) {
    auto& cs = cur->fn->consts;
    for (size_t i = 0; i < cs.size(); i++)
      if (cs[i] == v)
        return (u16)i;
    cs.push_back(v);
    return (u16)(cs.size() - 1);
  }
  u32 emit(u8 op, u32 a, u32 b = 0, i32 c = 0) {
    u32 pc = (u32)cur->fn->code.size();
    cur->fn->code.push_back(BC{op, (u8)a, (u16)b, c});
    return pc;
  }
  void patchJmp(u32 pc, u32 tgt) { cur->fn->code[pc].c = (i32)tgt - (i32)(pc + 1); }
  void patchBreaks(u32 endPc) {
    for (u32 b : cur->breaks.back())
      patchJmp(b, endPc);
    cur->breaks.pop_back();
  }
  i32 findLocal(const std::string& name) {
    for (int i = (int)cur->locals.size() - 1; i >= 0; i--)
      if (cur->locals[(size_t)i].name == name)
        return (i32)cur->locals[(size_t)i].reg;
    return -1;
  }
  u32 addLocal(const std::string& name) {
    u32 r = allocReg();
    cur->locals.push_back(Local{name, r, cur->scope});
    return r;
  }
  void popScope() {
    while (!cur->locals.empty() && cur->locals.back().scope == cur->scope)
      cur->locals.pop_back();
    cur->scope--;
    cur->freeReg = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
  }
  u32 exprTo(u32 dst) {
    u32 r = parseExpr();
    if (r != dst)
      emit(OP_MOVE, dst, r);
    return dst;
  }
  LuaFunc* parseFuncBody(const std::string& name) {
    LuaFunc* fn = vm.makeFunc(name);
    FnCtx ctx{fn, cur, {}, {}, 0, 0};
    cur = &ctx;
    expect(TK_LPAREN, "'('");
    if (lex.tok != TK_RPAREN)
      do {
        if (lex.tok != TK_IDENT) {
          fail("expected param");
          break;
        }
        addLocal(lex.text);
        fn->nparams++;
        lex.next();
      } while (accept(TK_COMMA));
    expect(TK_RPAREN, "')'");
    parseBlock();
    expect(TK_END, "'end'");
    emit(OP_RET, 0, 0);
    cur = ctx.parent;
    return fn;
  }
  u32 parseTableCtor() {
    expect(TK_LBRACE, "'{'");
    u32 t = allocReg();
    emit(OP_NEWTABLE, t);
    i64 arrIdx = 1;
    while (ok && lex.tok != TK_RBRACE && lex.tok != TK_EOF) {
      u32 saved = cur->freeReg, kr = 0;
      if (accept(TK_LBRACK)) {
        kr = parseExpr();
        expect(TK_RBRACK, "']'");
        expect(TK_ASSIGN, "'='");
      } else {
        Lexer snap = lex;
        std::string key = lex.text;
        if (lex.tok == TK_IDENT && (lex.next(), accept(TK_ASSIGN))) {
          kr = allocReg();
          emit(OP_LOADK, kr, addConst(valStr(vm.makeStr(key))));
        } else {
          lex = snap;
          kr = allocReg();
          emit(OP_LOADK, kr, addConst(valNum((double)arrIdx++)));
        }
      }
      u32 vr = parseExpr();
      emit(OP_SETTABLE, t, kr, (i32)vr);
      cur->freeReg = saved;
      if (!accept(TK_COMMA) && !accept(TK_SEMI))
        break;
    }
    expect(TK_RBRACE, "'}'");
    return t;
  }
  u32 parseCall(u32 fnReg) {
    u32 base = cur->freeReg;
    if (fnReg != base) {
      allocReg();
      emit(OP_MOVE, base, fnReg);
    } else
      cur->freeReg = base + 1;
    expect(TK_LPAREN, "'('");
    u32 nargs = 0;
    if (lex.tok != TK_RPAREN)
      do {
        u32 ar = allocReg(), saved = cur->freeReg;
        exprTo(ar);
        cur->freeReg = saved;
        nargs++;
      } while (accept(TK_COMMA));
    expect(TK_RPAREN, "')'");
    emit(OP_CALL, base, nargs);
    cur->freeReg = base + 1;
    return base;
  }
  u32 parsePostfix(LVal* outLv, bool* isCall) {
    if (isCall)
      *isCall = false;
    if (!outLv && lex.tok == TK_IDENT && lex.text == "math" && findLocal("math") < 0) {
      Lexer snap = lex;
      lex.next();
      if (accept(TK_DOT) && lex.tok == TK_IDENT) {
        std::string m = lex.text;
        lex.next();
        int iid = m == "sqrt" ? IN_SQRT : m == "abs" ? IN_ABS
                                      : m == "floor" ? IN_FLOOR
                                      : m == "min"   ? IN_MIN
                                      : m == "max"   ? IN_MAX
                                                     : -1;
        if (iid >= 0 && accept(TK_LPAREN)) {
          u32 want = (iid == IN_MIN || iid == IN_MAX) ? 2 : 1, base = cur->freeReg, n = 0;
          if (lex.tok != TK_RPAREN)
            do {
              u32 ar = allocReg(), saved = cur->freeReg;
              exprTo(ar);
              cur->freeReg = saved;
              n++;
            } while (accept(TK_COMMA));
          if (n == want && accept(TK_RPAREN)) {
            cur->freeReg = base;
            u32 dst = allocReg();
            emit(OP_INTRIN, dst, base, iid);
            if (isCall)
              *isCall = true;
            return dst;
          }
        }
      }
      lex = snap;
    }
    u32 reg = 0;
    LVal lv;
    bool hasLv = false;
    if (lex.tok == TK_NUM) {
      reg = allocReg();
      emit(OP_LOADK, reg, addConst(valNum(lex.num)));
      lex.next();
    } else if (lex.tok == TK_STR) {
      reg = allocReg();
      emit(OP_LOADK, reg, addConst(valStr(vm.makeStr(lex.text))));
      lex.next();
    } else if (lex.tok == TK_NIL || lex.tok == TK_TRUE || lex.tok == TK_FALSE) {
      u64 v = lex.tok == TK_NIL ? TAG_NIL : valBool(lex.tok == TK_TRUE);
      lex.next();
      reg = allocReg();
      emit(OP_LOADK, reg, addConst(v));
    } else if (lex.tok == TK_LBRACE) {
      reg = parseTableCtor();
    } else if (accept(TK_FUNCTION)) {
      reg = allocReg();
      emit(OP_LOADK, reg, addConst(valFunc(parseFuncBody("<anon>"))));
    } else if (accept(TK_LPAREN)) {
      reg = parseExpr();
      expect(TK_RPAREN, "')'");
    } else if (lex.tok == TK_IDENT) {
      std::string name = lex.text;
      lex.next();
      if (i32 lr = findLocal(name); lr >= 0) {
        reg = (u32)lr;
        lv = {LVal::REG, reg, 0};
        hasLv = true;
      } else if (cur->fn && cur->fn->name == name && cur->parent) {
        reg = allocReg();
        emit(OP_LOADK, reg, addConst(valFunc(cur->fn)));
      } else if (fileLocalFuncs.count(name)) {
        reg = allocReg();
        emit(OP_LOADK, reg, addConst(fileLocalFuncs[name]));
      } else {
        u32 gid = vm.internGlobal(name);
        lv = {LVal::GLOBAL, gid, 0};
        hasLv = true;
        if (!outLv || lex.tok == TK_LPAREN || lex.tok == TK_LBRACK || lex.tok == TK_DOT) {
          reg = allocReg();
          emit(OP_GETGLOBAL, reg, gid);
        }
      }
    } else {
      fail("unexpected token in expression");
      return allocReg();
    }

    while (ok && (lex.tok == TK_DOT || lex.tok == TK_LBRACK || lex.tok == TK_LPAREN)) {
      if (hasLv && lv.kind == LVal::INDEX) {
        u32 r = allocReg();
        emit(OP_GETTABLE, r, lv.reg, (i32)lv.keyReg);
        reg = r;
        hasLv = false;
      }
      if (lex.tok == TK_DOT || lex.tok == TK_LBRACK) {
        bool wasDot = lex.tok == TK_DOT;
        lex.next();
        u32 kr = 0;
        if (wasDot) {
          if (lex.tok != TK_IDENT) {
            fail("expected field");
            break;
          }
          kr = allocReg();
          emit(OP_LOADK, kr, addConst(valStr(vm.makeStr(lex.text))));
          lex.next();
        } else {
          kr = parseExpr();
          expect(TK_RBRACK, "']'");
        }
        if (outLv && lex.tok != TK_LPAREN && lex.tok != TK_LBRACK && lex.tok != TK_DOT) {
          lv = {LVal::INDEX, reg, kr};
          hasLv = true;
          break;
        }
        u32 dst = allocReg();
        emit(OP_GETTABLE, dst, reg, (i32)kr);
        reg = dst;
        hasLv = false;
        if (isCall)
          *isCall = false;
      } else {
        reg = parseCall(reg);
        hasLv = false;
        if (isCall)
          *isCall = true;
      }
    }
    if (outLv)
      *outLv = hasLv ? lv : LVal{LVal::REG, reg, 0};
    return reg;
  }
  u32 parseUnary() {
    u8 uop = accept(TK_MINUS) ? OP_NEG : accept(TK_NOT) ? OP_NOT
                                     : accept(TK_HASH)  ? OP_LEN
                                                        : 255;
    if (uop != 255) {
      u32 saved = cur->freeReg, r = parseUnary();
      cur->freeReg = saved;
      u32 dst = allocReg();
      emit(uop, dst, r);
      return dst;
    }
    return parsePostfix(nullptr, nullptr);
  }
  static int binPrec(TokKind k) {
    if (k == TK_OR)
      return 1;
    if (k == TK_AND)
      return 2;
    if (k == TK_EQ || k == TK_NE || k == TK_LT || k == TK_LE || k == TK_GT || k == TK_GE)
      return 3;
    if (k == TK_CONCAT)
      return 4;
    if (k == TK_PLUS || k == TK_MINUS)
      return 5;
    if (k == TK_STAR || k == TK_SLASH || k == TK_MOD)
      return 6;
    return 0;
  }
  u32 parseBin(int minPrec) {
    u32 saved = cur->freeReg, lhs = parseUnary();
    while (ok) {
      TokKind op = lex.tok;
      int prec = binPrec(op);
      if (prec < minPrec)
        break;
      lex.next();
      if (op == TK_AND || op == TK_OR) {
        u32 res = allocReg();
        if (res != lhs)
          emit(OP_MOVE, res, lhs);
        u32 jpc = emit(op == TK_AND ? OP_JMPF : OP_JMPT, res, 0, 0), rhsSaved = cur->freeReg;
        u32 rhs = parseBin(prec + 1);
        if (rhs != res)
          emit(OP_MOVE, res, rhs);
        cur->freeReg = rhsSaved;
        patchJmp(jpc, (u32)cur->fn->code.size());
        lhs = res;
        continue;
      }
      u32 rhs = parseBin(op == TK_CONCAT ? prec : prec + 1);
      cur->freeReg = saved;
      u32 dst = allocReg();
      if (op == TK_GT)
        emit(OP_LT, dst, rhs, (i32)lhs);
      else if (op == TK_GE)
        emit(OP_LE, dst, rhs, (i32)lhs);
      else {
        u8 b = op == TK_PLUS ? OP_ADD : op == TK_MINUS ? OP_SUB
                                    : op == TK_STAR    ? OP_MUL
                                    : op == TK_SLASH   ? OP_DIV
                                    : op == TK_MOD     ? OP_MOD
                                    : op == TK_CONCAT  ? OP_CONCAT
                                    : op == TK_EQ      ? OP_EQ
                                    : op == TK_NE      ? OP_NE
                                    : op == TK_LT      ? OP_LT
                                                       : OP_LE;
        emit(b, dst, lhs, (i32)rhs);
      }
      lhs = dst;
    }
    return lhs;
  }
  u32 parseExpr() { return parseBin(1); }
  void parseStmt() {
    u32 baseFree = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
    cur->freeReg = baseFree;
    if (accept(TK_SEMI))
      return;
    if (accept(TK_DO)) {
      cur->scope++;
      parseBlock();
      expect(TK_END, "'end'");
      popScope();
      return;
    }
    if (accept(TK_IF)) {
      std::vector<u32> ends;
      do {
        u32 cond = parseExpr();
        cur->freeReg = baseFree;
        expect(TK_THEN, "'then'");
        u32 jf = emit(OP_JMPF, cond, 0, 0);
        cur->scope++;
        parseBlock();
        popScope();
        if (lex.tok == TK_ELSEIF || lex.tok == TK_ELSE)
          ends.push_back(emit(OP_JMP, 0, 0, 0));
        patchJmp(jf, (u32)cur->fn->code.size());
      } while (accept(TK_ELSEIF));
      if (accept(TK_ELSE)) {
        cur->scope++;
        parseBlock();
        popScope();
      }
      expect(TK_END, "'end'");
      for (u32 j : ends)
        patchJmp(j, (u32)cur->fn->code.size());
      return;
    }
    if (accept(TK_WHILE)) {
      u32 start = (u32)cur->fn->code.size(), cond = parseExpr();
      cur->freeReg = baseFree;
      expect(TK_DO, "'do'");
      u32 jf = emit(OP_JMPF, cond, 0, 0);
      cur->breaks.push_back({});
      cur->scope++;
      parseBlock();
      popScope();
      expect(TK_END, "'end'");
      patchJmp(emit(OP_JMP, 0, 0, 0), start);
      u32 endPc = (u32)cur->fn->code.size();
      patchJmp(jf, endPc);
      patchBreaks(endPc);
      return;
    }
    if (accept(TK_REPEAT)) {
      u32 start = (u32)cur->fn->code.size();
      cur->breaks.push_back({});
      cur->scope++;
      parseBlock();
      expect(TK_UNTIL, "'until'");
      patchJmp(emit(OP_JMPF, parseExpr(), 0, 0), start);
      popScope();
      patchBreaks((u32)cur->fn->code.size());
      return;
    }
    if (accept(TK_FOR)) {
      if (lex.tok != TK_IDENT) {
        fail("expected loop var");
        return;
      }
      std::string var = lex.text;
      lex.next();
      expect(TK_ASSIGN, "'='");
      cur->scope++;
      u32 base = allocReg(), rLim = allocReg(), rStep = allocReg(), saved = cur->freeReg;
      exprTo(base);
      cur->freeReg = saved;
      expect(TK_COMMA, "','");
      exprTo(rLim);
      cur->freeReg = saved;
      if (accept(TK_COMMA)) {
        exprTo(rStep);
        cur->freeReg = saved;
      } else
        emit(OP_LOADK, rStep, addConst(valNum(1.0)));
      expect(TK_DO, "'do'");
      cur->locals.push_back({var, base, cur->scope});
      cur->locals.push_back({"(l)", rLim, cur->scope});
      cur->locals.push_back({"(s)", rStep, cur->scope});
      u32 prep = emit(OP_FORPREP, base, 0, 0), body = (u32)cur->fn->code.size();
      cur->breaks.push_back({});
      parseBlock();
      expect(TK_END, "'end'");
      patchJmp(emit(OP_FORLOOP, base, 0, 0), body);
      u32 endPc = (u32)cur->fn->code.size();
      patchJmp(prep, endPc);
      patchBreaks(endPc);
      popScope();
      return;
    }
    if (accept(TK_BREAK)) {
      if (cur->breaks.empty()) {
        fail("'break' outside loop");
        return;
      }
      cur->breaks.back().push_back(emit(OP_JMP, 0, 0, 0));
      return;
    }
    if (accept(TK_RETURN)) {
      if (lex.tok == TK_END || lex.tok == TK_ELSE || lex.tok == TK_ELSEIF || lex.tok == TK_UNTIL || lex.tok == TK_EOF || lex.tok == TK_SEMI)
        emit(OP_RET, 0, 0);
      else
        emit(OP_RET, parseExpr(), 1);
      accept(TK_SEMI);
      return;
    }
    if (accept(TK_FUNCTION)) {
      if (lex.tok != TK_IDENT) {
        fail("expected function name");
        return;
      }
      std::string name = lex.text;
      lex.next();
      if (accept(TK_DOT)) {
        std::string field = lex.text;
        expect(TK_IDENT, "method name");
        LuaFunc* fn = parseFuncBody(name + "." + field);
        u32 tr = allocReg(), kr = allocReg(), fr = allocReg();
        if (i32 lr = findLocal(name); lr >= 0)
          emit(OP_MOVE, tr, (u32)lr);
        else
          emit(OP_GETGLOBAL, tr, vm.internGlobal(name));
        emit(OP_LOADK, kr, addConst(valStr(vm.makeStr(field))));
        emit(OP_LOADK, fr, addConst(valFunc(fn)));
        emit(OP_SETTABLE, tr, kr, (i32)fr);
      } else {
        LuaFunc* fn = parseFuncBody(name);
        u32 fr = allocReg();
        emit(OP_LOADK, fr, addConst(valFunc(fn)));
        emit(OP_SETGLOBAL, fr, vm.internGlobal(name));
      }
      return;
    }
    if (accept(TK_LOCAL)) {
      if (accept(TK_FUNCTION)) {
        std::string name = lex.text;
        expect(TK_IDENT, "function name");
        u32 reg = addLocal(name);
        LuaFunc* fn = parseFuncBody(name);
        if (!cur->parent && cur->scope == 0)
          fileLocalFuncs[name] = valFunc(fn);
        emit(OP_LOADK, reg, addConst(valFunc(fn)));
        return;
      }
      std::vector<std::string> names;
      do {
        if (lex.tok != TK_IDENT) {
          fail("expected local name");
          return;
        }
        names.push_back(lex.text);
        lex.next();
      } while (accept(TK_COMMA));
      std::vector<u32> vals;
      if (accept(TK_ASSIGN))
        do {
          u32 r = allocReg(), saved = cur->freeReg;
          exprTo(r);
          cur->freeReg = saved;
          vals.push_back(r);
        } while (accept(TK_COMMA));
      cur->freeReg = baseFree;
      for (size_t i = 0; i < names.size(); i++) {
        u32 lr = addLocal(names[i]);
        if (i < vals.size()) {
          if (lr != vals[i])
            emit(OP_MOVE, lr, vals[i]);
        } else
          emit(OP_LOADK, lr, addConst(TAG_NIL));
      }
      return;
    }
    LVal firstLv;
    bool isCall = false;
    parsePostfix(&firstLv, &isCall);
    if (isCall && lex.tok != TK_ASSIGN && lex.tok != TK_COMMA)
      return;
    std::vector<LVal> lvs = {firstLv};
    while (accept(TK_COMMA)) {
      LVal lv;
      parsePostfix(&lv, nullptr);
      lvs.push_back(lv);
    }
    expect(TK_ASSIGN, "'='");
    std::vector<u32> rhs;
    do {
      u32 r = allocReg(), saved = cur->freeReg;
      exprTo(r);
      cur->freeReg = saved;
      rhs.push_back(r);
    } while (accept(TK_COMMA));
    for (size_t i = 0; i < lvs.size(); i++) {
      u32 vr = i < rhs.size() ? rhs[i] : allocReg();
      if (i >= rhs.size())
        emit(OP_LOADK, vr, addConst(TAG_NIL));
      const LVal& lv = lvs[i];
      if (lv.kind == LVal::REG) {
        if (lv.reg != vr)
          emit(OP_MOVE, lv.reg, vr);
      } else if (lv.kind == LVal::GLOBAL)
        emit(OP_SETGLOBAL, vr, lv.reg);
      else
        emit(OP_SETTABLE, lv.reg, lv.keyReg, (i32)vr);
    }
  }
  void parseBlock() {
    while (ok && lex.tok != TK_EOF && lex.tok != TK_END && lex.tok != TK_ELSE && lex.tok != TK_ELSEIF && lex.tok != TK_UNTIL)
      parseStmt();
  }
  LuaFunc* compileChunk(const std::string& name) {
    LuaFunc* fn = vm.makeFunc(name);
    FnCtx ctx{fn, nullptr, {}, {}, 0, 0};
    cur = &ctx;
    parseBlock();
    if (lex.tok != TK_EOF)
      fail("unexpected trailing token");
    emit(OP_RET, 0, 0);
    cur = nullptr;
    return ok ? fn : nullptr;
  }
};

// ── Bytecode Interpreter ────────────────────────────────────────────────────
u64 VM::execInterp(LuaFunc* fn, const u64* args, u64 nargs) {
  std::vector<u64> R(fn->nregs + 1, TAG_NIL);
  for (u32 i = 0; i < fn->nparams && i < nargs; i++)
    R[i] = args[i];
  const BC* code = fn->code.data();
  const u64* K = fn->consts.data();
  for (size_t pc = 0, n = fn->code.size(); pc < n;) {
    const BC& bc = code[pc++];
    switch (bc.op) {
    case OP_LOADK: R[bc.a] = K[bc.b]; break;
    case OP_MOVE: R[bc.a] = R[bc.b]; break;
    case OP_GETGLOBAL: R[bc.a] = globalVals[bc.b]; break;
    case OP_SETGLOBAL: globalVals[bc.b] = R[bc.a]; break;
    case OP_NEWTABLE: R[bc.a] = valTbl(makeTable()); break;
    case OP_GETTABLE: R[bc.a] = isTbl(R[bc.b]) ? asTbl(R[bc.b])->get(R[(u32)bc.c]) : TAG_NIL; break;
    case OP_SETTABLE:
      if (isTbl(R[bc.a]))
        asTbl(R[bc.a])->set(R[bc.b], R[(u32)bc.c]);
      break;
    case OP_LEN:
      R[bc.a] = valNum(isTbl(R[bc.b]) ? (double)asTbl(R[bc.b])->length() : isStr(R[bc.b]) ? (double)asStr(R[bc.b])->s.size()
                                                                                          : 0.0);
      break;
    case OP_ADD: R[bc.a] = valNum(asNum(R[bc.b]) + asNum(R[(u32)bc.c])); break;
    case OP_SUB: R[bc.a] = valNum(asNum(R[bc.b]) - asNum(R[(u32)bc.c])); break;
    case OP_MUL: R[bc.a] = valNum(asNum(R[bc.b]) * asNum(R[(u32)bc.c])); break;
    case OP_DIV: R[bc.a] = valNum(asNum(R[bc.b]) / asNum(R[(u32)bc.c])); break;
    case OP_MOD: R[bc.a] = valNum(luaMod(asNum(R[bc.b]), asNum(R[(u32)bc.c]))); break;
    case OP_CONCAT: R[bc.a] = valStr(makeStr(toString(R[bc.b]) + toString(R[(u32)bc.c]))); break;
    case OP_NEG: R[bc.a] = valNum(-asNum(R[bc.b])); break;
    case OP_NOT: R[bc.a] = valBool(!isTruthy(R[bc.b])); break;
    case OP_EQ: R[bc.a] = valBool(luaEq(R[bc.b], R[(u32)bc.c])); break;
    case OP_NE: R[bc.a] = valBool(!luaEq(R[bc.b], R[(u32)bc.c])); break;
    case OP_LT:
    case OP_LE: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      bool r = (isNum(x) && isNum(y))   ? (bc.op == OP_LT ? asNum(x) < asNum(y) : asNum(x) <= asNum(y))
               : (isStr(x) && isStr(y)) ? (bc.op == OP_LT ? asStr(x)->s < asStr(y)->s : asStr(x)->s <= asStr(y)->s)
                                        : false;
      R[bc.a] = valBool(r);
      break;
    }
    case OP_JMP: pc = (size_t)((ptrdiff_t)pc + bc.c); break;
    case OP_JMPF:
      if (!isTruthy(R[bc.a]))
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    case OP_JMPT:
      if (isTruthy(R[bc.a]))
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    case OP_FORPREP: {
      double i = asNum(R[bc.a]), lim = asNum(R[bc.a + 1]), st = asNum(R[bc.a + 2]);
      if (!(st > 0 ? i <= lim : i >= lim))
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    }
    case OP_FORLOOP: {
      double i = asNum(R[bc.a]) + asNum(R[bc.a + 2]), lim = asNum(R[bc.a + 1]), st = asNum(R[bc.a + 2]);
      R[bc.a] = valNum(i);
      if (st > 0 ? i <= lim : i >= lim)
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    }
    case OP_CALL: R[bc.a] = call(R[bc.a], &R[bc.a + 1], bc.b); break;
    case OP_INTRIN: {
      double x = asNum(R[bc.b]), y = (bc.c == IN_MIN || bc.c == IN_MAX) ? asNum(R[bc.b + 1]) : 0.0;
      double r = bc.c == IN_SQRT ? std::sqrt(x) : bc.c == IN_ABS ? std::fabs(x)
                                              : bc.c == IN_FLOOR ? std::floor(x)
                                              : bc.c == IN_MIN   ? (x < y ? x : y)
                                                                 : (x > y ? x : y);
      R[bc.a] = valNum(r);
      break;
    }
    case OP_RET: return bc.b ? R[bc.a] : TAG_NIL;
    }
  }
  return TAG_NIL;
}

u64 VM::call(u64 callee, u64* args, u64 nargs) {
  if (isCFunc(callee))
    return callCFunc(asCFunc(callee), args, nargs);
  if (!isFunc(callee))
    return TAG_NIL;
  LuaFunc* fn = asFunc(callee);
  fn->callCount++;
  if (!interpOnly && target && !fn->jitEntry && !fn->jitTried && (forceJit || fn->callCount >= jitThreshold))
    jitCompile(fn);
  return (!interpOnly && fn->jitEntry) ? fn->jitEntry(this, args, nargs) : execInterp(fn, args, nargs);
}

// ── Host Callbacks & RIR SSA JIT Compiler ───────────────────────────────────
static double hostFloor(double x) { return std::floor(x); }
static double hostGetTblNum(VM*, u64 t, double k) {
  u64 v = isTbl(t) ? asTbl(t)->get(valNum(k)) : TAG_NIL;
  return isNum(v) ? asNum(v) : 0.0;
}
static void hostSetTblNum(VM*, u64 t, double k, double v) {
  if (isTbl(t))
    asTbl(t)->set(valNum(k), valNum(v));
}
static double hostLenNum(VM*, u64 t) { return isTbl(t) ? (double)asTbl(t)->length() : 0.0; }
static u64 hostCallInterp(VM* vm, u64 fn, u64* a, u64 n) { return vm->execInterp((LuaFunc*)(uintptr_t)fn, a, n); }
static u64 hostNewTbl(VM* vm) { return valTbl(vm->makeTable()); }
static u64 hostGetTbl(VM*, u64 t, u64 k) { return isTbl(t) ? asTbl(t)->get(k) : TAG_NIL; }
static void hostSetTbl(VM*, u64 t, u64 k, u64 v) {
  if (isTbl(t))
    asTbl(t)->set(k, v);
}
static u64 hostLen(VM*, u64 v) { return valNum(isTbl(v) ? (double)asTbl(v)->length() : isStr(v) ? (double)asStr(v)->s.size()
                                                                                                : 0.0); }
static u64 hostConcat(VM* vm, u64 a, u64 b) { return valStr(vm->makeStr(vm->toString(a) + vm->toString(b))); }
static u64 hostCall(VM* vm, u64 c, u64* a, u64 n) { return vm->call(c, a, n); }
static u64 hostArith(VM*, u64 op, u64 a, u64 b) {
  double x = asNum(a), y = asNum(b);
  return valNum(op == OP_ADD ? x + y : op == OP_SUB ? x - y
                                   : op == OP_MUL   ? x * y
                                   : op == OP_DIV   ? x / y
                                                    : luaMod(x, y));
}
static u64 hostCmp(VM*, u64 op, u64 a, u64 b) {
  if (op == OP_EQ || op == OP_NE)
    return valBool(op == OP_EQ ? luaEq(a, b) : !luaEq(a, b));
  if (isNum(a) && isNum(b))
    return valBool(op == OP_LT ? asNum(a) < asNum(b) : asNum(a) <= asNum(b));
  if (isStr(a) && isStr(b))
    return valBool(op == OP_LT ? asStr(a)->s < asStr(b)->s : asStr(a)->s <= asStr(b)->s);
  return valBool(false);
}
static u64 hostIntrin(VM*, u64 id, u64 a, u64 b) {
  double x = asNum(a), y = asNum(b);
  return valNum(id == IN_SQRT ? std::sqrt(x) : id == IN_ABS ? std::fabs(x)
                                           : id == IN_FLOOR ? std::floor(x)
                                           : id == IN_MIN   ? (x < y ? x : y)
                                                            : (x > y ? x : y));
}

enum RegKind : u8 { RK_UNDEF = 0,
                    RK_NUM = 1,
                    RK_TBL = 2,
                    RK_BOOL = 3,
                    RK_FN = 4,
                    RK_ANY = 5 };
struct CallSite {
  u32 pc;
  LuaFunc* callee;
};
struct NumInfo {
  std::vector<u8> paramKind, usedMask, reached, moveKind;
  std::vector<std::pair<u32, u64>> gGuards;
  std::vector<LuaFunc*> callees;
};

static bool analyzeNumeric(VM& vm, LuaFunc* fn, std::unordered_map<LuaFunc*, NumInfo>& allInfo,
                           std::unordered_map<LuaFunc*, std::vector<CallSite>>& allCalls) {
  u32 n = fn->nregs;
  size_t nc = fn->code.size();
  if (!nc)
    return false;
  NumInfo info;
  info.paramKind.assign(fn->nparams, RK_NUM);
  info.usedMask.assign(n, 0);
  info.reached.assign(nc, 0);
  info.moveKind.assign(nc, RK_UNDEF);
  for (const BC& bc : fn->code)
    if ((bc.op == OP_GETTABLE || bc.op == OP_LEN) && bc.b < fn->nparams)
      info.paramKind[bc.b] = RK_TBL;
    else if (bc.op == OP_SETTABLE && bc.a < fn->nparams)
      info.paramKind[bc.a] = RK_TBL;

  std::vector<std::vector<u8>> st(nc, std::vector<u8>(n, RK_UNDEF));
  std::vector<std::vector<LuaFunc*>> fnSt(nc, std::vector<LuaFunc*>(n, nullptr));
  info.reached[0] = 1;
  for (u32 p = 0; p < fn->nparams; p++)
    st[0][p] = info.paramKind[p];

  auto merge = [&](size_t dst, const std::vector<u8>& cur, const std::vector<LuaFunc*>& cfn) -> bool {
    if (dst >= nc)
      return false;
    if (!info.reached[dst]) {
      info.reached[dst] = 1;
      st[dst] = cur;
      fnSt[dst] = cfn;
      return true;
    }
    bool chg = false;
    for (u32 r = 0; r < n; r++) {
      if (cur[r] == RK_UNDEF || (st[dst][r] == cur[r] && (cur[r] != RK_FN || fnSt[dst][r] == cfn[r])))
        continue;
      if (st[dst][r] == RK_UNDEF) {
        st[dst][r] = cur[r];
        fnSt[dst][r] = cfn[r];
        chg = true;
      } else if (st[dst][r] != RK_ANY) {
        st[dst][r] = RK_ANY;
        fnSt[dst][r] = nullptr;
        chg = true;
      }
    }
    return chg;
  };
  for (int it = 0, chg = 1; chg && it < 64; it++) {
    chg = 0;
    for (size_t pc = 0; pc < nc; pc++) {
      if (!info.reached[pc])
        continue;
      auto cur = st[pc];
      auto cfn = fnSt[pc];
      const BC& bc = fn->code[pc];
      if (bc.op == OP_LOADK) {
        u64 v = fn->consts[bc.b];
        if (isNum(v)) {
          cur[bc.a] = RK_NUM;
          cfn[bc.a] = nullptr;
        } else if (isFunc(v)) {
          cur[bc.a] = RK_FN;
          cfn[bc.a] = asFunc(v);
        } else
          return false;
      } else if (bc.op == OP_MOVE) {
        cur[bc.a] = cur[bc.b];
        cfn[bc.a] = cfn[bc.b];
      } else if (bc.op == OP_GETGLOBAL) {
        if (!isFunc(vm.globalVals[bc.b]))
          return false;
        cur[bc.a] = RK_FN;
        cfn[bc.a] = asFunc(vm.globalVals[bc.b]);
      } else if ((bc.op >= OP_ADD && bc.op <= OP_MOD) || bc.op == OP_NEG || bc.op == OP_INTRIN ||
                 bc.op == OP_GETTABLE || bc.op == OP_LEN || bc.op == OP_CALL || bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        cur[bc.a] = RK_NUM;
        cfn[bc.a] = nullptr;
      } else if ((bc.op >= OP_EQ && bc.op <= OP_LE) || bc.op == OP_NOT) {
        cur[bc.a] = RK_BOOL;
        cfn[bc.a] = nullptr;
      } else if (bc.op != OP_SETTABLE && bc.op != OP_JMP && bc.op != OP_JMPF && bc.op != OP_JMPT && bc.op != OP_RET)
        return false;

      if (bc.op == OP_JMP)
        chg |= merge((size_t)((ptrdiff_t)pc + 1 + bc.c), cur, cfn);
      else if (bc.op == OP_JMPF || bc.op == OP_JMPT || bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        chg |= merge((size_t)((ptrdiff_t)pc + 1 + bc.c), cur, cfn);
        chg |= merge(pc + 1, cur, cfn);
      } else if (bc.op != OP_RET)
        chg |= merge(pc + 1, cur, cfn);
    }
  }

  std::vector<CallSite> calls;
  for (u32 p = 0; p < fn->nparams; p++)
    info.usedMask[p] |= (u8)(1u << info.paramKind[p]);
  for (size_t pc = 0; pc < nc; pc++) {
    if (!info.reached[pc])
      continue;
    const auto& cur = st[pc];
    const BC& bc = fn->code[pc];
    auto use = [&](u32 r, u8 k) { info.usedMask[r] |= (u8)(1u << k); };
    if (bc.op == OP_LOADK) {
      if (isNum(fn->consts[bc.b]))
        use(bc.a, RK_NUM);
    } else if (bc.op == OP_MOVE) {
      u8 k = cur[bc.b];
      if (k < RK_NUM || k > RK_FN)
        return false;
      info.moveKind[pc] = k;
      if (k != RK_FN) {
        use(bc.a, k);
        use(bc.b, k);
      }
    } else if (bc.op == OP_GETGLOBAL) {
      u64 v = vm.globalVals[bc.b];
      if (!isFunc(v))
        return false;
      info.gGuards.push_back({bc.b, v});
    } else if ((bc.op >= OP_ADD && bc.op <= OP_MOD) || (bc.op >= OP_EQ && bc.op <= OP_LE)) {
      if (cur[bc.b] != RK_NUM || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, bc.op <= OP_MOD ? RK_NUM : RK_BOOL);
    } else if (bc.op == OP_NEG) {
      if (cur[bc.b] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
    } else if (bc.op == OP_NOT) {
      if (cur[bc.b] != RK_BOOL)
        return false;
      use(bc.a, RK_BOOL);
    } else if (bc.op == OP_INTRIN) {
      if (cur[bc.b] != RK_NUM || ((bc.c == IN_MIN || bc.c == IN_MAX) && cur[bc.b + 1u] != RK_NUM))
        return false;
      use(bc.a, RK_NUM);
    } else if (bc.op == OP_GETTABLE) {
      if (cur[bc.b] != RK_TBL || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
      use(bc.b, RK_TBL);
    } else if (bc.op == OP_SETTABLE) {
      if (cur[bc.a] != RK_TBL || cur[bc.b] != RK_NUM || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, RK_TBL);
    } else if (bc.op == OP_LEN) {
      if (cur[bc.b] != RK_TBL)
        return false;
      use(bc.a, RK_NUM);
      use(bc.b, RK_TBL);
    } else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
      if (cur[bc.a] != RK_BOOL)
        return false;
    } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
      if (cur[bc.a] != RK_NUM || cur[bc.a + 1u] != RK_NUM || cur[bc.a + 2u] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
      use(bc.a + 1u, RK_NUM);
      use(bc.a + 2u, RK_NUM);
    } else if (bc.op == OP_CALL) {
      LuaFunc* callee = fnSt[pc][bc.a];
      if (cur[bc.a] != RK_FN || !callee || callee->nparams != bc.b)
        return false;
      calls.push_back({(u32)pc, callee});
      use(bc.a, RK_NUM);
      info.callees.push_back(callee);
    } else if (bc.op == OP_RET) {
      if (!bc.b || cur[bc.a] != RK_NUM)
        return false;
    }
  }

  allInfo[fn] = info;
  allCalls[fn] = calls;
  for (LuaFunc* callee : info.callees)
    if (!allInfo.count(callee) && !analyzeNumeric(vm, callee, allInfo, allCalls))
      return false;
  for (const CallSite& cs : calls) {
    const BC& bc = fn->code[cs.pc];
    for (u32 k = 0; k < cs.callee->nparams; k++)
      if (st[cs.pc][bc.a + 1u + k] != allInfo[cs.callee].paramKind[k])
        return false;
  }
  return true;
}

struct IRBuilder {
  IRFunc* f;
  static const Loc L;
  Inst* arg(Block* b, u32 i, u8 ty) {
    Inst* a = f->emitEnd(b, Op::Arg, ty);
    a->imm = i;
    return a;
  }
  Inst* cW(Block* b, i64 v) { return f->emitConstEnd(b, v, IT_W); }
  Inst* cF(Block* b, double d) {
    i64 u = 0;
    std::memcpy(&u, &d, 8);
    return f->emitConstEnd(b, u, IT_F64);
  }
  Inst* slot(Block* b, u32 bytes = 8) {
    u32 idx = f->slots.n;
    f->slots.push(Slot{bytes, 8});
    Inst* s = f->emitEnd(b, Op::Slot, IT_W);
    s->imm = idx;
    return s;
  }
  Inst* ld(Block* b, Inst* p, u8 ty, u8 tc) {
    Inst* i = f->emitEnd(b, Op::Load, ty, L, p);
    i->size = 8;
    i->tc = tc;
    return i;
  }
  void st(Block* b, Inst* p, Inst* v, u8 tc) {
    Inst* i = f->emitEnd(b, Op::Store, IT_VOID, L, p, v);
    i->size = 8;
    i->tc = tc;
  }
  Inst* call(Block* b, u32 idx, u8 ret, std::initializer_list<Inst*> args) {
    Inst* c = f->emitEnd(b, Op::Call, ret);
    c->imm = idx;
    for (Inst* a : args)
      addArg(c, a);
    return c;
  }
  Inst* forCond(Block* b, Inst* iv, Inst* lim, Inst* step) {
    Inst* pos = f->emitEnd(b, Op::FLt, IT_W, L, cF(b, 0.0), step);
    Inst* le = f->emitEnd(b, Op::FLe, IT_W, L, iv, lim);
    Inst* ge = f->emitEnd(b, Op::FLe, IT_W, L, lim, iv);
    return f->emitEnd(b, Op::Select, IT_W, L, pos, le, ge);
  }
};
const Loc IRBuilder::L = IRFunc::zeroLoc;

static IRFunc* addIRFunc(IRModule& M, const std::string& name, u8 ret, std::initializer_list<u8> params, bool exp) {
  IRFunc* f = M.A.make<IRFunc>();
  f->name = strtab.intern(name.c_str());
  f->index = M.funcs.n;
  f->retTy = ret;
  f->retVal = ret != IT_VOID;
  f->exported = exp;
  for (u8 t : params)
    f->paramTy.push(t);
  f->nparams = f->paramTy.n;
  M.funcs.push(f);
  return f;
}

struct HostDecls {
  u32 getTblNum, setTblNum, lenNum, callInterp, newTbl, getTbl, setTbl, len, concat, call, arith, cmp, intrin;
};
static HostDecls declareHosts(IRModule& M, Vec<JitSym>& syms) {
  auto reg = [&](const char* n, void* p, u8 r, std::initializer_list<u8> ps) {
    syms.push(JitSym{n, p});
    return addIRFunc(M, n, r, ps, false)->index;
  };
  syms.push(JitSym{"__rv_floor", (void*)&hostFloor});
  return {
      reg("lua_gettable_num", (void*)&hostGetTblNum, IT_F64, {IT_W, IT_W, IT_F64}),
      reg("lua_settable_num", (void*)&hostSetTblNum, IT_VOID, {IT_W, IT_W, IT_F64, IT_F64}),
      reg("lua_len_num", (void*)&hostLenNum, IT_F64, {IT_W, IT_W}),
      reg("lua_call_interp", (void*)&hostCallInterp, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_newtable", (void*)&hostNewTbl, IT_W, {IT_W}),
      reg("lua_gettable", (void*)&hostGetTbl, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_settable", (void*)&hostSetTbl, IT_VOID, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_len", (void*)&hostLen, IT_W, {IT_W, IT_W}),
      reg("lua_concat", (void*)&hostConcat, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_call", (void*)&hostCall, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_arith", (void*)&hostArith, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_cmp", (void*)&hostCmp, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_intrin", (void*)&hostIntrin, IT_W, {IT_W, IT_W, IT_W, IT_W}),
  };
}

static std::vector<Block*> buildBlocks(IRFunc* f, const std::vector<BC>& code) {
  std::vector<u8> ld(code.size() + 1, 0);
  if (!code.empty())
    ld[0] = 1;
  for (size_t pc = 0; pc < code.size(); pc++) {
    const BC& bc = code[pc];
    if (bc.op >= OP_JMP && bc.op <= OP_FORLOOP) {
      size_t tgt = (size_t)((ptrdiff_t)pc + 1 + bc.c);
      if (tgt <= code.size())
        ld[tgt] = 1;
      ld[pc + 1] = 1;
    } else if (bc.op == OP_RET && pc + 1 < code.size())
      ld[pc + 1] = 1;
  }
  std::vector<Block*> bm(code.size() + 1, nullptr);
  for (size_t pc = 0; pc <= code.size(); pc++)
    if (ld[pc])
      bm[pc] = f->newBlock(nullptr);
  return bm;
}

static void emitNumericFunc(IRFunc* f, LuaFunc* fn, const NumInfo& info, const std::vector<CallSite>& calls,
                            const std::unordered_map<LuaFunc*, NumInfo>& allInfo,
                            const std::unordered_map<LuaFunc*, u32>& numIdx, const HostDecls& H) {
  IRBuilder B{f};
  Block* entry = f->newBlock(nullptr);
  Inst* vmArg = B.arg(entry, 0, IT_W);
  std::vector<Inst*> numS(fn->nregs, nullptr), boolS(fn->nregs, nullptr), tblS(fn->nregs, nullptr);
  for (u32 r = 0; r < fn->nregs; r++) {
    if (info.usedMask[r] & (1u << RK_NUM)) {
      numS[r] = B.slot(entry);
      B.st(entry, numS[r], (r < fn->nparams && info.paramKind[r] == RK_NUM) ? B.arg(entry, r + 1, IT_F64) : B.cF(entry, 0.0), TC_FLOAT + 3);
    }
    if (info.usedMask[r] & (1u << RK_BOOL)) {
      boolS[r] = B.slot(entry);
      B.st(entry, boolS[r], B.cW(entry, 0), TC_INT + 3);
    }
    if (info.usedMask[r] & (1u << RK_TBL)) {
      tblS[r] = B.slot(entry);
      B.st(entry, tblS[r], (r < fn->nparams && info.paramKind[r] == RK_TBL) ? B.arg(entry, r + 1, IT_W) : B.cW(entry, 0), TC_INT + 3);
    }
  }
  std::unordered_map<u32, LuaFunc*> callAt;
  for (const CallSite& cs : calls)
    callAt[cs.pc] = cs.callee;
  auto bmap = buildBlocks(f, fn->code);
  irEmitBr(f, entry, bmap[0], B.L);

  auto ldN = [&](Block* b, u32 r) { return B.ld(b, numS[r], IT_F64, TC_FLOAT + 3); };
  auto stN = [&](Block* b, u32 r, Inst* v) { B.st(b, numS[r], v, TC_FLOAT + 3); };
  auto ldB = [&](Block* b, u32 r) { return B.ld(b, boolS[r], IT_W, TC_INT + 3); };
  auto stB = [&](Block* b, u32 r, Inst* v) { B.st(b, boolS[r], v, TC_INT + 3); };
  auto ldT = [&](Block* b, u32 r) { return B.ld(b, tblS[r], IT_W, TC_INT + 3); };
  auto stT = [&](Block* b, u32 r, Inst* v) { B.st(b, tblS[r], v, TC_INT + 3); };

  auto emitMath = [&](Block* b, const BC& bc, auto&& getN) {
    if (bc.op >= OP_ADD && bc.op <= OP_DIV) {
      Op op = bc.op == OP_ADD ? Op::FAdd : bc.op == OP_SUB ? Op::FSub
                                       : bc.op == OP_MUL   ? Op::FMul
                                                           : Op::FDiv;
      stN(b, bc.a, f->emitEnd(b, op, IT_F64, B.L, getN(bc.b), getN((u32)bc.c)));
    } else if (bc.op == OP_MOD) {
      Inst *x = getN(bc.b), *y = getN((u32)bc.c);
      Inst* q = f->emitEnd(b, Op::FRound, IT_F64, B.L, f->emitEnd(b, Op::FDiv, IT_F64, B.L, x, y));
      q->imm = FR_FLOOR;
      stN(b, bc.a, f->emitEnd(b, Op::FSub, IT_F64, B.L, x, f->emitEnd(b, Op::FMul, IT_F64, B.L, q, y)));
    } else if (bc.op == OP_NEG) {
      stN(b, bc.a, f->emitEnd(b, Op::FNeg, IT_F64, B.L, getN(bc.b)));
    } else if (bc.op == OP_INTRIN) {
      Inst *x = getN(bc.b), *r = nullptr;
      if (bc.c == IN_SQRT)
        r = f->emitEnd(b, Op::FSqrt, IT_F64, B.L, x);
      else if (bc.c == IN_ABS)
        r = f->emitEnd(b, Op::FAbs, IT_F64, B.L, x);
      else if (bc.c == IN_FLOOR) {
        r = f->emitEnd(b, Op::FRound, IT_F64, B.L, x);
        r->imm = FR_FLOOR;
      } else {
        r = f->emitEnd(b, bc.c == IN_MIN ? Op::FMin : Op::FMax, IT_F64, B.L, x, getN(bc.b + 1));
        r->imm = FMM_ORD;
      }
      stN(b, bc.a, r);
    }
  };

  // Pre-loop table-guard hoisting for read-only `for i = start, lim, 1` loops with invariant `t[i]`
  auto tryHoistFor = [&](Block*& cur, size_t pc) {
    const BC& prep = fn->code[pc];
    size_t after = (size_t)((ptrdiff_t)pc + 1 + prep.c);
    if (after < pc + 2 || after > fn->code.size())
      return;
    size_t lpc = after - 1;
    const BC& lp = fn->code[lpc];
    if (lp.op != OP_FORLOOP || lp.a != prep.a || (size_t)((ptrdiff_t)lpc + 1 + lp.c) != pc + 1)
      return;
    u32 iv = prep.a;
    std::vector<u32> tbls;
    std::vector<u8> wr(fn->nregs, 0);
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if ((ib.op >= OP_JMP && ib.op <= OP_FORLOOP) || ib.op == OP_RET || ib.op == OP_SETTABLE || ib.op == OP_CALL ||
          ib.op == OP_GETGLOBAL || ib.op == OP_SETGLOBAL)
        return;
      wr[ib.a] = 1;
      if (ib.op == OP_GETTABLE && (u32)ib.c == iv) {
        bool seen = false;
        for (u32 t : tbls)
          seen |= (t == ib.b);
        if (!seen)
          tbls.push_back(ib.b);
      }
    }
    if (tbls.empty() || wr[iv] || wr[iv + 1] || wr[iv + 2])
      return;
    for (u32 t : tbls)
      if (wr[t])
        return;

    Block *slowBB = f->newBlock(nullptr), *chkBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fHead = f->newBlock(nullptr);
    Inst *sF = ldN(cur, iv), *lF = ldN(cur, iv + 1), *stF = ldN(cur, iv + 2), *c1 = B.cF(cur, 1.0);
    Inst *sI = f->emitEnd(cur, Op::FToI, IT_W, B.L, sF), *lI = f->emitEnd(cur, Op::FToI, IT_W, B.L, lF);
    sI->sign = lI->sign = true;
    Inst *sB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, sI), *lB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, lI);
    sB->sign = lB->sign = true;
    Inst* ok = f->emitEnd(cur, Op::FEq, IT_W, B.L, stF, c1);
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FLe, IT_W, B.L, c1, sF));
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FLe, IT_W, B.L, sF, lF));
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, sB, sF));
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, lB, lF));
    irEmitCondBr(f, cur, ok, chkBB, slowBB, B.L);

    cur = chkBB;
    std::unordered_map<u32, Inst*> ptrs;
    for (u32 t : tbls) {
      Inst* tv = ldT(cur, t);
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      Block* okT = f->newBlock(nullptr);
      irEmitCondBr(f, cur, isT, okT, slowBB, B.L);
      cur = okT;
      Inst* tp = f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)PAYLOAD));
      Inst* ap = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
      Inst* al = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
      Inst* okA = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::Ne, IT_W, B.L, ap, B.cW(cur, 0)), f->emitEnd(cur, Op::LeS, IT_W, B.L, lI, al));
      Block* nxt = f->newBlock(nullptr);
      irEmitCondBr(f, cur, okA, nxt, slowBB, B.L);
      cur = nxt;
      ptrs[t] = ap;
    }
    irEmitBr(f, cur, fPre, B.L);

    Inst* idxS = B.slot(fPre);
    B.st(fPre, idxS, f->emitEnd(fPre, Op::Sub, IT_W, B.L, sI, B.cW(fPre, 1)), TC_INT + 3);
    irEmitBr(f, fPre, fHead, B.L);

    Inst* idx = B.ld(fHead, idxS, IT_W, TC_INT + 3);
    auto getF = [&](u32 r) -> Inst* {
      if (r != iv)
        return ldN(fHead, r);
      Inst* fv = f->emitEnd(fHead, Op::IToF, IT_F64, B.L, f->emitEnd(fHead, Op::Add, IT_W, B.L, idx, B.cW(fHead, 1)));
      fv->sign = true;
      return fv;
    };
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_LOADK)
        stN(fHead, ib.a, B.cF(fHead, asNum(fn->consts[ib.b])));
      else if (ib.op == OP_MOVE)
        stN(fHead, ib.a, getF(ib.b));
      else if (ib.op == OP_GETTABLE && (u32)ib.c == iv && ptrs.count(ib.b)) {
        Inst* el = f->emitEnd(fHead, Op::Add, IT_W, B.L, ptrs[ib.b], f->emitEnd(fHead, Op::Shl, IT_W, B.L, idx, B.cW(fHead, 3)));
        stN(fHead, ib.a, B.ld(fHead, el, IT_F64, TC_FLOAT + 3));
      } else if (ib.op == OP_GETTABLE)
        stN(fHead, ib.a, B.call(fHead, H.getTblNum, IT_F64, {vmArg, ldT(fHead, ib.b), getF((u32)ib.c)}));
      else if (ib.op == OP_LEN)
        stN(fHead, ib.a, B.call(fHead, H.lenNum, IT_F64, {vmArg, ldT(fHead, ib.b)}));
      else
        emitMath(fHead, ib, getF);
    }
    Inst* nxtI = f->emitEnd(fHead, Op::Add, IT_W, B.L, idx, B.cW(fHead, 1));
    B.st(fHead, idxS, nxtI, TC_INT + 3);
    irEmitCondBr(f, fHead, f->emitEnd(fHead, Op::LtS, IT_W, B.L, nxtI, lI), fHead, bmap[after], B.L);
    cur = slowBB;
  };

  auto emitTblAcc = [&](Block*& cur, bool isSt, u32 tR, u32 kR, u32 vR) {
    Inst *tv = ldT(cur, tR), *kf = ldN(cur, kR), *val = isSt ? ldN(cur, vR) : nullptr;
    Inst* ki = f->emitEnd(cur, Op::FToI, IT_W, B.L, kf);
    ki->sign = true;
    Inst* kb = f->emitEnd(cur, Op::IToF, IT_F64, B.L, ki);
    kb->sign = true;
    Inst* ok1 = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::FEq, IT_W, B.L, kb, kf),
                           f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL)));
    Block *chk = f->newBlock(nullptr), *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    irEmitCondBr(f, cur, ok1, chk, slow, B.L);
    Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
    Inst* ap = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
    Inst* al = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
    Inst* i0 = f->emitEnd(chk, Op::Sub, IT_W, B.L, ki, B.cW(chk, 1));
    irEmitCondBr(f, chk, f->emitEnd(chk, Op::And, IT_W, B.L, f->emitEnd(chk, Op::Ne, IT_W, B.L, ap, B.cW(chk, 0)), f->emitEnd(chk, Op::LtU, IT_W, B.L, i0, al)), fast, slow, B.L);
    Inst* el = f->emitEnd(fast, Op::Add, IT_W, B.L, ap, f->emitEnd(fast, Op::Shl, IT_W, B.L, i0, B.cW(fast, 3)));
    if (isSt)
      B.st(fast, el, val, TC_FLOAT + 3);
    else
      stN(fast, vR, B.ld(fast, el, IT_F64, TC_FLOAT + 3));
    irEmitBr(f, fast, mrg, B.L);
    if (isSt)
      B.call(slow, H.setTblNum, IT_VOID, {vmArg, tv, kf, val});
    else
      stN(slow, vR, B.call(slow, H.getTblNum, IT_F64, {vmArg, tv, kf}));
    irEmitBr(f, slow, mrg, B.L);
    cur = mrg;
  };

  Block* cur = bmap[0];
  for (size_t pc = 0; pc < fn->code.size(); pc++) {
    if (pc > 0 && bmap[pc]) {
      if (!cur->term())
        irEmitBr(f, cur, bmap[pc], B.L);
      cur = bmap[pc];
    }
    if (!info.reached[pc] || cur->term())
      continue;
    const BC& bc = fn->code[pc];
    if (bc.op == OP_GETGLOBAL || (bc.op == OP_LOADK && isFunc(fn->consts[bc.b])))
      continue;
    auto getN = [&](u32 r) { return ldN(cur, r); };
    if (bc.op == OP_LOADK)
      stN(cur, bc.a, B.cF(cur, asNum(fn->consts[bc.b])));
    else if (bc.op == OP_MOVE) {
      u8 k = info.moveKind[pc];
      if (k == RK_NUM)
        stN(cur, bc.a, ldN(cur, bc.b));
      else if (k == RK_BOOL)
        stB(cur, bc.a, ldB(cur, bc.b));
      else if (k == RK_TBL)
        stT(cur, bc.a, ldT(cur, bc.b));
    } else if (bc.op == OP_GETTABLE)
      emitTblAcc(cur, false, bc.b, (u32)bc.c, bc.a);
    else if (bc.op == OP_SETTABLE)
      emitTblAcc(cur, true, bc.a, bc.b, (u32)bc.c);
    else if (bc.op == OP_LEN)
      stN(cur, bc.a, B.call(cur, H.lenNum, IT_F64, {vmArg, ldT(cur, bc.b)}));
    else if ((bc.op >= OP_ADD && bc.op <= OP_MOD) || bc.op == OP_NEG || bc.op == OP_INTRIN)
      emitMath(cur, bc, getN);
    else if (bc.op == OP_NOT)
      stB(cur, bc.a, f->emitEnd(cur, Op::Eq, IT_W, B.L, ldB(cur, bc.b), B.cW(cur, 0)));
    else if (bc.op >= OP_EQ && bc.op <= OP_LE) {
      Op op = bc.op == OP_EQ ? Op::FEq : bc.op == OP_NE ? Op::FNe
                                     : bc.op == OP_LT   ? Op::FLt
                                                        : Op::FLe;
      stB(cur, bc.a, f->emitEnd(cur, op, IT_W, B.L, ldN(cur, bc.b), ldN(cur, (u32)bc.c)));
    } else if (bc.op == OP_JMP)
      irEmitBr(f, cur, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
    else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
      Block *t = bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], *fl = bmap[pc + 1];
      irEmitCondBr(f, cur, ldB(cur, bc.a), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t, B.L);
    } else if (bc.op == OP_FORPREP) {
      tryHoistFor(cur, pc);
      irEmitCondBr(f, cur, B.forCond(cur, ldN(cur, bc.a), ldN(cur, bc.a + 1), ldN(cur, bc.a + 2)), bmap[pc + 1], bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
    } else if (bc.op == OP_FORLOOP) {
      Inst *st = ldN(cur, bc.a + 2), *iv = f->emitEnd(cur, Op::FAdd, IT_F64, B.L, ldN(cur, bc.a), st);
      stN(cur, bc.a, iv);
      irEmitCondBr(f, cur, B.forCond(cur, iv, ldN(cur, bc.a + 1), st), bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], bmap[pc + 1], B.L);
    } else if (bc.op == OP_CALL) {
      LuaFunc* ce = callAt[(u32)pc];
      const NumInfo& ci = allInfo.at(ce);
      std::vector<Inst*> ca = {vmArg};
      for (u32 k = 0; k < ce->nparams; k++)
        ca.push_back(ci.paramKind[k] == RK_NUM ? ldN(cur, bc.a + 1u + k) : ldT(cur, bc.a + 1u + k));
      Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
      call->imm = numIdx.at(ce);
      for (Inst* a : ca)
        addArg(call, a);
      stN(cur, bc.a, call);
    } else if (bc.op == OP_RET)
      f->emitEnd(cur, Op::Ret, IT_VOID, B.L, ldN(cur, bc.a));
  }
  if (!cur->term())
    f->emitEnd(cur, Op::Ret, IT_VOID, B.L, B.cF(cur, 0.0));
}

static void emitNumericWrapper(VM& vm, IRFunc* f, LuaFunc* fn, const NumInfo& info,
                               const std::unordered_map<LuaFunc*, NumInfo>& allInfo, u32 numIdx, const HostDecls& H) {
  IRBuilder B{f};
  Block *cur = f->newBlock(nullptr), *fb = f->newBlock(nullptr);
  Inst *vmA = B.arg(cur, 0, IT_W), *argsP = B.arg(cur, 1, IT_W), *nargs = B.arg(cur, 2, IT_W);
  f->emitEnd(fb, Op::Ret, IT_VOID, B.L, B.call(fb, H.callInterp, IT_W, {vmA, B.cW(fb, (i64)(uintptr_t)fn), argsP, nargs}));
  auto guard = [&](Inst* cond) { Block* nxt = f->newBlock(nullptr); irEmitCondBr(f, cur, cond, nxt, fb, B.L); cur = nxt; };
  if (fn->nparams)
    guard(f->emitEnd(cur, Op::LeU, IT_W, B.L, B.cW(cur, fn->nparams), nargs));
  std::unordered_map<u32, u64> gg;
  for (auto& kv : allInfo)
    for (auto& g : kv.second.gGuards)
      gg[g.first] = g.second;
  for (auto& g : gg)
    guard(f->emitEnd(cur, Op::Eq, IT_W, B.L, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[g.first]), IT_W, TC_INT + 3), B.cW(cur, (i64)g.second)));
  std::vector<Inst*> ca = {vmA};
  for (u32 p = 0; p < fn->nparams; p++) {
    Inst* raw = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, argsP, B.cW(cur, (i64)p * 8)), IT_W, TC_INT + 3);
    if (info.paramKind[p] == RK_NUM) {
      guard(f->emitEnd(cur, Op::LtU, IT_W, B.L, raw, B.cW(cur, (i64)TAG_NIL)));
      ca.push_back(f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, raw));
    } else {
      guard(f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, raw, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL)));
      ca.push_back(raw);
    }
  }
  Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
  call->imm = numIdx;
  for (Inst* a : ca)
    addArg(call, a);
  f->emitEnd(cur, Op::Ret, IT_VOID, B.L, f->emitEnd(cur, Op::Bitcast, IT_W, B.L, call));
}

static void emitGeneralFunc(VM& vm, IRFunc* f, LuaFunc* fn, const HostDecls& H) {
  IRBuilder B{f};
  Block* entry = f->newBlock(nullptr);
  Inst *vmA = B.arg(entry, 0, IT_W), *argsP = B.arg(entry, 1, IT_W), *nargs = B.arg(entry, 2, IT_W);
  u32 maxA = 1;
  for (const BC& bc : fn->code)
    if (bc.op == OP_CALL && bc.b > maxA)
      maxA = bc.b;
  Inst *callBuf = B.slot(entry, maxA * 8), *cNil = B.cW(entry, (i64)TAG_NIL);
  std::vector<Inst*> slots(fn->nregs);
  for (u32 r = 0; r < fn->nregs; r++) {
    slots[r] = B.slot(entry);
    B.st(entry, slots[r], cNil, TC_INT + 3);
  }
  Block* cur = entry;
  for (u32 p = 0; p < fn->nparams; p++) {
    Block *lb = f->newBlock(nullptr), *nb = f->newBlock(nullptr);
    irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, B.L, B.cW(cur, p), nargs), lb, nb, B.L);
    B.st(lb, slots[p], B.ld(lb, f->emitEnd(lb, Op::Add, IT_W, B.L, argsP, B.cW(lb, (i64)p * 8)), IT_W, TC_INT + 3), TC_INT + 3);
    irEmitBr(f, lb, nb, B.L);
    cur = nb;
  }
  auto bmap = buildBlocks(f, fn->code);
  irEmitBr(f, cur, bmap[0], B.L);
  auto ld = [&](Block* b, u32 r) { return B.ld(b, slots[r], IT_W, TC_INT + 3); };
  auto st = [&](Block* b, u32 r, Inst* v) { B.st(b, slots[r], v, TC_INT + 3); };
  auto truthy = [&](Block* b, Inst* v) {
    return f->emitEnd(b, Op::And, IT_W, B.L, f->emitEnd(b, Op::Ne, IT_W, B.L, v, B.cW(b, (i64)TAG_NIL)),
                      f->emitEnd(b, Op::Ne, IT_W, B.L, v, B.cW(b, (i64)TAG_BOOL)));
  };

  cur = bmap[0];
  for (size_t pc = 0; pc < fn->code.size(); pc++) {
    if (pc > 0 && bmap[pc]) {
      if (!cur->term())
        irEmitBr(f, cur, bmap[pc], B.L);
      cur = bmap[pc];
    }
    if (cur->term())
      continue;
    const BC& bc = fn->code[pc];
    if (bc.op == OP_LOADK)
      st(cur, bc.a, B.cW(cur, (i64)fn->consts[bc.b]));
    else if (bc.op == OP_MOVE)
      st(cur, bc.a, ld(cur, bc.b));
    else if (bc.op == OP_GETGLOBAL)
      st(cur, bc.a, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), IT_W, TC_INT + 3));
    else if (bc.op == OP_SETGLOBAL)
      B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), ld(cur, bc.a), TC_INT + 3);
    else if (bc.op == OP_NEWTABLE)
      st(cur, bc.a, B.call(cur, H.newTbl, IT_W, {vmA}));
    else if (bc.op == OP_GETTABLE)
      st(cur, bc.a, B.call(cur, H.getTbl, IT_W, {vmA, ld(cur, bc.b), ld(cur, (u32)bc.c)}));
    else if (bc.op == OP_SETTABLE)
      B.call(cur, H.setTbl, IT_VOID, {vmA, ld(cur, bc.a), ld(cur, bc.b), ld(cur, (u32)bc.c)});
    else if (bc.op == OP_LEN)
      st(cur, bc.a, B.call(cur, H.len, IT_W, {vmA, ld(cur, bc.b)}));
    else if (bc.op >= OP_ADD && bc.op <= OP_DIV) {
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c), *tag = B.cW(cur, (i64)TAG_NIL);
      Inst* ok = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::LtU, IT_W, B.L, x, tag), f->emitEnd(cur, Op::LtU, IT_W, B.L, y, tag));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      irEmitCondBr(f, cur, ok, fast, slow, B.L);
      Op fop = bc.op == OP_ADD ? Op::FAdd : bc.op == OP_SUB ? Op::FSub
                                        : bc.op == OP_MUL   ? Op::FMul
                                                            : Op::FDiv;
      Inst* fr = f->emitEnd(fast, fop, IT_F64, B.L, f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, x), f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, y));
      st(fast, bc.a, f->emitEnd(fast, Op::Bitcast, IT_W, B.L, fr));
      irEmitBr(f, fast, mrg, B.L);
      st(slow, bc.a, B.call(slow, H.arith, IT_W, {vmA, B.cW(slow, bc.op), x, y}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
    } else if (bc.op == OP_MOD)
      st(cur, bc.a, B.call(cur, H.arith, IT_W, {vmA, B.cW(cur, OP_MOD), ld(cur, bc.b), ld(cur, (u32)bc.c)}));
    else if (bc.op == OP_CONCAT)
      st(cur, bc.a, B.call(cur, H.concat, IT_W, {vmA, ld(cur, bc.b), ld(cur, (u32)bc.c)}));
    else if (bc.op == OP_NEG)
      st(cur, bc.a, f->emitEnd(cur, Op::Bitcast, IT_W, B.L, f->emitEnd(cur, Op::FNeg, IT_F64, B.L, f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.b)))));
    else if (bc.op == OP_NOT)
      st(cur, bc.a, f->emitEnd(cur, Op::Or, IT_W, B.L, B.cW(cur, (i64)TAG_BOOL), f->emitEnd(cur, Op::Eq, IT_W, B.L, truthy(cur, ld(cur, bc.b)), B.cW(cur, 0))));
    else if (bc.op >= OP_EQ && bc.op <= OP_LE)
      st(cur, bc.a, B.call(cur, H.cmp, IT_W, {vmA, B.cW(cur, bc.op), ld(cur, bc.b), ld(cur, (u32)bc.c)}));
    else if (bc.op == OP_JMP)
      irEmitBr(f, cur, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
    else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
      Block *t = bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], *fl = bmap[pc + 1];
      irEmitCondBr(f, cur, truthy(cur, ld(cur, bc.a)), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t, B.L);
    } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
      Inst *iv = f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.a)), *lim = f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.a + 1)), *step = f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.a + 2));
      if (bc.op == OP_FORLOOP) {
        iv = f->emitEnd(cur, Op::FAdd, IT_F64, B.L, iv, step);
        st(cur, bc.a, f->emitEnd(cur, Op::Bitcast, IT_W, B.L, iv));
      }
      Block *t = bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], *fl = bmap[pc + 1];
      irEmitCondBr(f, cur, B.forCond(cur, iv, lim, step), bc.op == OP_FORLOOP ? t : fl, bc.op == OP_FORLOOP ? fl : t, B.L);
    } else if (bc.op == OP_CALL) {
      for (u32 k = 0; k < bc.b; k++)
        B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), ld(cur, bc.a + 1u + k), TC_INT + 3);
      st(cur, bc.a, B.call(cur, H.call, IT_W, {vmA, ld(cur, bc.a), callBuf, B.cW(cur, bc.b)}));
    } else if (bc.op == OP_INTRIN) {
      Inst* b2 = (bc.c == IN_MIN || bc.c == IN_MAX) ? ld(cur, bc.b + 1) : B.cW(cur, (i64)TAG_NIL);
      st(cur, bc.a, B.call(cur, H.intrin, IT_W, {vmA, B.cW(cur, bc.c), ld(cur, bc.b), b2}));
    } else if (bc.op == OP_RET)
      f->emitEnd(cur, Op::Ret, IT_VOID, B.L, bc.b ? ld(cur, bc.a) : B.cW(cur, (i64)TAG_NIL));
  }
  if (!cur->term())
    f->emitEnd(cur, Op::Ret, IT_VOID, B.L, B.cW(cur, (i64)TAG_NIL));
}

void VM::jitCompile(LuaFunc* root) {
  root->jitTried = true;
  if (!target)
    return;
  IRModule M;
  M.wordBits = target->wordBits();
  M.ptrBits = target->ptrBits();
  M.bigEndian = target->bigEndian;
  M.cc = target->cc;
  Vec<JitSym> syms;
  HostDecls H = declareHosts(M, syms);

  std::unordered_map<LuaFunc*, NumInfo> allInfo;
  std::unordered_map<LuaFunc*, std::vector<CallSite>> allCalls;
  std::vector<std::pair<LuaFunc*, std::string>> entries;
  if (analyzeNumeric(*this, root, allInfo, allCalls)) {
    std::unordered_map<LuaFunc*, u32> numIdx;
    std::vector<LuaFunc*> batch;
    for (auto& kv : allInfo)
      batch.push_back(kv.first);
    for (size_t i = 0; i < batch.size(); i++) {
      LuaFunc* fn = batch[i];
      IRFunc* nf = addIRFunc(M, "lua_num_" + std::to_string(i), IT_F64, {IT_W}, false);
      for (u32 p = 0; p < fn->nparams; p++)
        nf->paramTy.push(allInfo[fn].paramKind[p] == RK_NUM ? IT_F64 : IT_W);
      nf->nparams = nf->paramTy.n;
      numIdx[fn] = nf->index;
    }
    for (size_t i = 0; i < batch.size(); i++) {
      LuaFunc* fn = batch[i];
      emitNumericFunc(M.funcs[numIdx[fn]], fn, allInfo[fn], allCalls[fn], allInfo, numIdx, H);
      std::string en = "lua_entry_" + std::to_string(i);
      emitNumericWrapper(*this, addIRFunc(M, en, IT_W, {IT_W, IT_W, IT_W}, true), fn, allInfo[fn], allInfo, numIdx[fn], H);
      entries.push_back({fn, en});
      fn->isNumeric = true;
    }
  } else {
    emitGeneralFunc(*this, addIRFunc(M, "lua_gen", IT_W, {IT_W, IT_W, IT_W}, true), root, H);
    entries.push_back({root, "lua_gen"});
  }

  CompileOptions opt;
  opt.optLevel = 2;
  opt.assoc = 1;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  auto img = std::make_unique<JitImage>();
  Obj o;
  StrBuf err;
  if (!jitCompileIR(M, *target, opt, *img, o, &err, &syms)) {
    std::fprintf(stderr, "luajit: JIT failed for '%s': %s\n", root->name.c_str(), err.c_str());
    return;
  }
  for (auto& e : entries)
    if (void* p = img->lookup(o, e.second.c_str())) {
      e.first->jitEntry = (JitEntryFn)p;
      e.first->jitTried = true;
      jitCompiled++;
    }
  jitImages.push_back(std::move(img));
}

// ── Built-in Verification & Benchmark Suite ─────────────────────────────────
static u64 runSource(VM& vm, const char* src, const char* name, bool& ok) {
  Parser P(vm, src, std::strlen(src));
  LuaFunc* chunk = P.compileChunk(name);
  if (!chunk) {
    std::fprintf(stderr, "parse error in %s: %s\n", name, P.error.c_str());
    ok = false;
    return TAG_NIL;
  }
  ok = true;
  return vm.call(valFunc(chunk), nullptr, 0);
}

static bool runBenchSuite(bool verifyIr, bool dumpIr) {
  struct Case {
    const char *name, *code, *callExpr;
  };
  static const Case cases[] = {
      {"fib(30)",
       "function fib(n)\n  if n < 2 then return n end\n  return fib(n - 1) + fib(n - 2)\nend\n",
       "return fib(30)"},
      {"mandelbrot(200)",
       R"lua(
function mandelbrot(size, max_iter)
  local count = 0
  for y = 0, size - 1 do
    local ci = 2.0 * y / size - 1.0
    for x = 0, size - 1 do
      local cr = 2.0 * x / size - 1.5
      local zr, zi, it = 0.0, 0.0, 0
      while it < max_iter and zr * zr + zi * zi <= 4.0 do
        local nt = zr * zr - zi * zi + cr
        zi = 2.0 * zr * zi + ci
        zr = nt
        it = it + 1
      end
      if it == max_iter then count = count + 1 end
    end
  end
  return count
end
)lua",
       "return mandelbrot(200, 100)"},
      {"dot(50k x 200)",
       R"lua(
function dot(a, b, n)
  local s = 0.0
  for i = 1, n do s = s + a[i] * b[i] end
  return s
end
function run_dot()
  local n, a, b = 50000, {}, {}
  for i = 1, n do a[i] = (i % 7) - 3; b[i] = (i % 5) - 2 end
  local total = 0.0
  for r = 1, 200 do total = total + dot(a, b, n) end
  return total
end
)lua",
       "return run_dot()"},
      {"dynamic+tables",
       R"lua(
local function classify(x)
  if x < 0 then return "neg" elseif x == 0 then return "zero" else return "pos" end
end
function dyn_test(n)
  local t = {10, 20, 30, name = "rivr", ok = true}
  local sum = #t + t[1] + t[2] + t[3]
  t[2] = "demoted"
  local s = t.name .. ":" .. t[2] .. ":" .. classify(-5) .. ":" .. classify(0) .. ":" .. classify(3)
  local i = 0
  while i < n do
    i = i + 1
    local k = "k" .. (i % 16)
    t[k] = (t[k] or 0) + math.floor(math.sqrt(i * i)) + math.abs(-2) + math.min(3, 5) + math.max(1, 4)
    if i == 10000 then break end
  end
  local r = 0
  repeat r = r + 1 until r >= 10
  local acc = sum + r + #s
  for j = 0, 15 do acc = acc + (t["k" .. j] or 0) end
  if not false and (nil or t.ok) then acc = acc + 1 end
  return acc
end
)lua",
       "return dyn_test(5000)"},
  };

  std::printf("rivr Lua JIT prototype (%s)\n", hostTarget() ? hostTarget() : "interp-only");
  std::printf("%-18s %12s %12s %10s %14s %s\n", "benchmark", "interp (ms)", "rir-jit (ms)", "speedup", "result", "check");
  std::printf("------------------------------------------------------------------------------\n");
  bool allOk = true;
  for (const Case& c : cases) {
    VM vmI, vmJ;
    vmI.interpOnly = vmI.silentPrint = vmJ.forceJit = vmJ.silentPrint = true;
    vmJ.verifyIr = verifyIr;
    vmJ.dumpIr = dumpIr;
    bool ok1 = false, ok2 = false;
    runSource(vmI, c.code, c.name, ok1);
    runSource(vmJ, c.code, c.name, ok2);
    if (!ok1 || !ok2)
      return false;
    Parser pI(vmI, c.callExpr, std::strlen(c.callExpr)), pJ(vmJ, c.callExpr, std::strlen(c.callExpr));
    LuaFunc *callI = pI.compileChunk("call"), *callJ = pJ.compileChunk("call");
    if (!callI || !callJ)
      return false;
    u64 resJ = vmJ.call(valFunc(callJ), nullptr, 0);  // warmup JIT + verify-ir
    auto t0 = std::chrono::steady_clock::now();
    u64 resI = vmI.call(valFunc(callI), nullptr, 0);
    auto t1 = std::chrono::steady_clock::now();
    resJ = vmJ.call(valFunc(callJ), nullptr, 0);
    auto t2 = std::chrono::steady_clock::now();
    double msI = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double msJ = std::chrono::duration<double, std::milli>(t2 - t1).count();
    bool match = luaEq(resI, resJ);
    allOk &= match;
    std::printf("%-18s %12.3f %12.3f %9.1fx %14s %s\n", c.name, msI, msJ, msJ > 0 ? msI / msJ : 0.0,
                vmJ.toString(resJ).c_str(), match ? "OK" : "MISMATCH");
  }
  return allOk;
}

int main(int argc, char** argv) {
  bool runBench = false, interpOnly = false, forceJit = false, dumpIr = false, verifyIr = true;
  const char* file = nullptr;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--bench" || a == "--test")
      runBench = true;
    else if (a == "--interp")
      interpOnly = true;
    else if (a == "--jit")
      forceJit = true;
    else if (a == "--dump-ir")
      dumpIr = true;
    else if (a == "--verify-ir")
      verifyIr = true;
    else if (a == "--no-verify-ir")
      verifyIr = false;
    else
      file = argv[i];
  }
  if (runBench || !file)
    return runBenchSuite(verifyIr, dumpIr) ? 0 : 1;
  u32 len = 0;
  char* src = readFile(file, len);
  VM vm;
  vm.interpOnly = interpOnly;
  vm.forceJit = forceJit;
  vm.dumpIr = dumpIr;
  vm.verifyIr = verifyIr;
  bool ok = false;
  runSource(vm, src, file, ok);
  std::free(src);
  return ok ? 0 : 1;
}
