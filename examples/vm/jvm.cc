// rivr - Java VM (.class loader + interpreter + GC + RIR method JIT)
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/link.h"
#include "comp/compile.h"
#include "vm_bigint.h"
#include "vm_jit.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <functional>
#include <memory>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

enum JType : uint8_t {
  JT_VOID,
  JT_INT,
  JT_LONG,
  JT_FLOAT,
  JT_DOUBLE,
  JT_REF,
};

static bool isCat2(JType t) { return t == JT_LONG || t == JT_DOUBLE; }
static u8 toIRType(JType t) {
  return t == JT_VOID ? IT_VOID : t == JT_FLOAT ? IT_F32
                              : t == JT_DOUBLE  ? IT_F64
                                                : IT_W;
}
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

enum HeapKind : uint32_t {
  HK_OBJ = 0,
  HK_STRING = 1,
  HK_STRBUF = 2,
  HK_CLASS = 3,
  // 4..11 = JVM newarray atype:
  // 4=T_BOOLEAN, 5=T_CHAR, 6=T_FLOAT, 7=T_DOUBLE, 8=T_BYTE, 9=T_SHORT, 10=T_INT, 11=T_LONG
  HK_REF_ARRAY = 12,
  HK_LAMBDA = 13,
  HK_STRING_BOX = 14,
};

struct JClass;
struct JLambdaInfo;

// 16-byte object/array header so double[] elements start 16-byte aligned for SIMD.
struct alignas(16) JHeader {
  uint32_t kind;  // HeapKind
  int32_t len;    // array length (offset 4) or string byte length
  JClass* cls;    // runtime class pointer (offset 8)
};
static_assert(offsetof(JHeader, len) == 4 && offsetof(JHeader, cls) == 8 && sizeof(JHeader) == 16, "JHeader layout");

struct JStrBufBody {
  JHeader* buf;  // managed T_BYTE array
  int32_t count;
  int32_t pad;
};
struct JClassObjBody {
  JClass* target;
};
struct JLambdaBody {
  JLambdaInfo* info;
  // Followed immediately by uint64_t caps[len] (offset 24)
};

struct ElemDesc {
  uint8_t shift;
  bool sign;
  JType ty;
};
static constexpr ElemDesc kArrElem[8] = {
    {2, true, JT_INT},     // iaload/iastore
    {3, true, JT_LONG},    // laload/lastore
    {2, true, JT_FLOAT},   // faload/fastore
    {3, true, JT_DOUBLE},  // daload/dastore
    {3, false, JT_REF},    // aaload/aastore
    {0, true, JT_INT},     // baload/bastore
    {1, false, JT_INT},    // caload/castore
    {1, true, JT_INT},     // saload/sastore
};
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
  static constexpr uint8_t sz[] = {0, 0, 0, 0, 1, 2, 4, 8, 1, 2, 4, 8, 8};
  return a < countof(sz) && sz[a] ? sz[a] : 8;
}
static const char* atypeArrayName(uint8_t a) {
  static constexpr const char* nm[] = {
      "",
      "",
      "",
      "",
      "[Z",
      "[C",
      "[F",
      "[D",
      "[B",
      "[S",
      "[I",
      "[J",
      "[Ljava/lang/Object;",
  };
  return a < countof(nm) ? nm[a] : "[Ljava/lang/Object;";
}
static uint8_t descToAtype(char c) {
  switch (c) {
  case 'Z': return 4;
  case 'C': return 5;
  case 'F': return 6;
  case 'D': return 7;
  case 'B': return 8;
  case 'S': return 9;
  case 'I': return 10;
  case 'J': return 11;
  default: return HK_REF_ARRAY;
  }
}

// --- Standard JVM .class binary model ---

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
  CP_MethodHandle = 15,
  CP_MethodType = 16,
  CP_Dynamic = 17,
  CP_InvokeDynamic = 18,
  CP_Module = 19,
  CP_Package = 20,
};

struct CpEntry {
  uint8_t tag = 0;
  uint32_t u1 = 0, u2 = 0;
  int64_t i64 = 0;
  float f32 = 0;
  double f64 = 0;
  std::string str;
};

struct BootstrapMethod {
  uint16_t methodHandleIdx = 0;
  std::vector<uint16_t> args;
};

struct JExceptionHandler {
  uint16_t startPc = 0, endPc = 0, handlerPc = 0, catchType = 0;
};

struct JAnnoVal {
  uint8_t tag = 0;  // 'B','C','D','F','I','J','S','Z','s','e','c','@','['
  int64_t i64 = 0;
  float f32 = 0;
  double f64 = 0;
  std::string str;   // string value, class desc, or enum type desc
  std::string str2;  // enum const name
  std::vector<JAnnoVal> arr;
};

struct JAnnotation {
  std::string typeName;  // internal class name (e.g. "MyAnno")
  std::vector<std::pair<std::string, JAnnoVal>> values;
};

struct JField {
  uint16_t flags = 0;
  std::string name, desc;
  JType ty = JT_INT;
  uint8_t size = 4;
  bool isSigned = true, isStatic = false;
  uint32_t offset = 0;
  uint16_t constValIdx = 0;
  std::vector<JAnnotation> annotations;
};

struct JLineNum {
  uint16_t startPc = 0, line = 0;
};

struct JMethod {
  uint16_t flags = 0, maxStack = 0, maxLocals = 0;
  std::string name, desc, symName;
  std::vector<JType> params;
  std::vector<char> paramRaw;
  JType ret = JT_VOID;
  std::vector<uint8_t> code;
  std::vector<JExceptionHandler> exHandlers;
  std::vector<JLineNum> lineNumbers;
  std::vector<JAnnotation> annotations;
  bool isStatic = false, isAbstract = false, isPrivate = false, isSynchronized = false;
  uint32_t vtableIdx = ~0u;
  uint32_t irFuncIdx = ~0u;
  void* jitFn = nullptr;
  JClass* owner = nullptr;

  int32_t lineForPc(size_t pc) const {
    int32_t ln = -1;
    for (const JLineNum& e : lineNumbers)
      if (e.startPc <= pc)
        ln = (int32_t)e.line;
    return ln;
  }
};

struct VTableEntry {
  std::string name, desc;
  JMethod* method = nullptr;
  JClass* owner = nullptr;
};

struct JClass {
  uint16_t flags = 0;
  std::string name, superName, sourceFile;
  std::vector<std::string> ifaceNames;
  JClass* superCls = nullptr;
  std::vector<JClass*> interfaces;
  std::vector<JClass*> subclasses;
  std::vector<CpEntry> cp;
  std::vector<BootstrapMethod> bootstrapMethods;
  std::vector<JField> fields;
  std::vector<JMethod> methods;
  std::vector<VTableEntry> vtable;
  std::vector<JMethod*> vtableMethods;
  std::vector<uint32_t> refFieldOffsets;
  std::vector<uint64_t> statics;
  std::vector<JType> staticTypes;
  std::vector<JAnnotation> annotations;
  uint32_t instSize = sizeof(JHeader);
  bool isBuiltin = false, isArray = false, isInterface = false, isAbstract = false, isPrimitive = false;
  bool layoutDone = false, clinitDone = false, hasClinit = false, gapUsed = false;
  JClass* elemCls = nullptr;
  uint8_t elemAtype = 0;
  JHeader* classObj = nullptr;
  JLambdaInfo* lambdaInfo = nullptr;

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
  void nameAndType(uint16_t nt, std::string& nm, std::string& ds) const {
    if (nt < cp.size() && cp[nt].tag == CP_NameAndType) {
      nm = utf8((uint16_t)cp[nt].u1);
      ds = utf8((uint16_t)cp[nt].u2);
    }
  }
};

struct JLambdaInfo {
  JClass* ifaceCls = nullptr;
  JClass* synthCls = nullptr;
  std::string samName, samDesc, instDesc;
  std::vector<JType> capTypes, samParams, instParams;
  std::vector<char> capRaw, samRaw, instRaw;
  JType samRet = JT_VOID, instRet = JT_VOID;
  char samRetRaw = 'V', instRetRaw = 'V';
  uint8_t implKind = 0;  // 5=virtual, 6=static, 7=special, 8=newSpecial, 9=interface
  std::string implClsName, implMethodName, implMethodDesc;
  std::vector<JType> implParams;
  std::vector<char> implRaw;
  JType implRet = JT_VOID;
  JClass* implCls = nullptr;
  JMethod* implMethod = nullptr;
  bool directJitOk = false;
};

struct JRecordGetter {
  uint8_t kind = 0;  // 1=getField, 5..9=method
  JField* field = nullptr;
  JMethod* method = nullptr;
  char rawTy = 'L';
};

struct JRecordBsmInfo {
  JClass* recordCls = nullptr;
  std::string opName;  // "equals", "hashCode", "toString"
  std::vector<std::string> names;
  std::vector<JRecordGetter> getters;
};

struct JSwitchLabel {
  uint8_t kind = 0;  // 0=class, 1=string, 2=int
  JClass* cls = nullptr;
  std::string str;
  int32_t iVal = 0;
};

struct JSwitchBsmInfo {
  bool isEnumSwitch = false;
  std::vector<JSwitchLabel> labels;
};

struct RxProg;
static void deleteRxProg(RxProg* p);
static void jvmShutdownAllExecutors();

struct JvmRuntime;
static JvmRuntime* gRt = nullptr;

// --- Slab Heap & Conservative-Stack / Exact-Heap Mark-Sweep GC ---

static constexpr size_t kSlabSize = 65536;
static constexpr size_t kSlabMask = kSlabSize - 1;
static constexpr size_t kSlabDataOff = 2048;
static constexpr size_t kMaxSmallBytes = 512;
static constexpr size_t kNumSizeClasses = (kMaxSmallBytes >> 4) + 1;  // 1..32 -> 16..512 bytes
static constexpr size_t kSlabWords = 64;                              // 64 * 64 = 4096 slots max per slab

struct FreeNode {
  FreeNode* next;
  uint32_t slotIdx;
};

struct SlabHeader {
  uint32_t sizeClass;
  uint32_t slotSize;
  uint32_t capacity;
  uint32_t bump;
  uint64_t invSlotMul;  // fixed-point reciprocal for O(1) index calculation during GC
  uint64_t allocBits[kSlabWords];
  uint64_t markBits[kSlabWords];
};
static_assert(sizeof(SlabHeader) <= kSlabDataOff, "SlabHeader fits before payload");

struct LargeObj {
  JHeader* ptr;
  size_t bytes;
};

struct InterpFrame {
  std::vector<JVal>* loc;
  std::vector<JVal>* stk;
  JClass* cls;
  JMethod* method;
  const volatile size_t* pcPtr;
  InterpFrame* prev;
};

struct ExcFrame {
  jmp_buf jb;
  ExcFrame* prev;
  InterpFrame* savedInterp;
  size_t savedSyncDepth;
};

static thread_local uintptr_t gStackBottom = 0;
static thread_local InterpFrame* gInterpTop = nullptr;
static thread_local ExcFrame* gExcTop = nullptr;
static thread_local JHeader* gPendingExc = nullptr;
static thread_local JHeader* gCurThread = nullptr;
static thread_local std::vector<void*> gSyncStack;

static std::atomic<int32_t> gLiveThreads{1};
static std::atomic<bool> gMultiThreaded{false};
static pthread_mutex_t gHeapMutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t gRtMutex = PTHREAD_MUTEX_INITIALIZER;
static std::vector<JHeader*> gThreadRoots;

struct JMonitor {
  pthread_mutex_t mtx;
  pthread_cond_t lockCv;
  pthread_cond_t waitCv;
  pthread_t owner{};
  int32_t count = 0;
  JMonitor() {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&lockCv, nullptr);
    pthread_cond_init(&waitCv, nullptr);
  }
  ~JMonitor() {
    pthread_cond_destroy(&waitCv);
    pthread_cond_destroy(&lockCv);
    pthread_mutex_destroy(&mtx);
  }
};
static pthread_mutex_t gMonitorTableMtx = PTHREAD_MUTEX_INITIALIZER;
static std::unordered_map<void*, std::unique_ptr<JMonitor>> gMonitorTable;

static JHeader* gSystemOut = nullptr;
static JHeader* gSystemErr = nullptr;
static JHeader* gSystemIn = nullptr;
static JHeader* gIntCache[256] = {};
static JHeader* gBoolCache[2] = {};

struct FastBump {
  uint8_t* ptr = nullptr;
  uint8_t* end = nullptr;
};

struct GcHeap {
  struct SizeClass {
    FreeNode* freeHead = nullptr;
    SlabHeader* activeSlab = nullptr;
  };
  FastBump fastBump[kNumSizeClasses];
  SizeClass classes[kNumSizeClasses];
  std::vector<SlabHeader*> slabs;  // sorted by address for O(log N) conservative lookup
  std::vector<SlabHeader*> emptySlabs;
  struct NativeHandle {
    JHeader* owner;
    void* ptr;
    void (*dtor)(void*);
  };
  std::vector<LargeObj> largeObjs;
  std::vector<std::pair<JHeader*, RxProg*>> rxProgs;
  std::vector<NativeHandle> nativeHandles;
  std::unordered_map<std::string, JHeader*> internedStrings;
  size_t bytesSinceGc = 0;
  size_t gcThreshold = 32 * 1024 * 1024;
  size_t totalAllocBytes = 0;
  size_t gcRuns = 0;
  bool gcEnabled = true;

  void setAllocRange(SlabHeader* sh, uint32_t from, uint32_t to) {
    if (from >= to)
      return;
    uint32_t w0 = from >> 6, w1 = (to - 1) >> 6;
    uint64_t m0 = ~0ULL << (from & 63);
    uint64_t m1 = (to & 63) ? ((1ULL << (to & 63)) - 1ULL) : ~0ULL;
    if (w0 == w1) {
      sh->allocBits[w0] |= m0 & m1;
      return;
    }
    sh->allocBits[w0] |= m0;
    for (uint32_t w = w0 + 1; w < w1; w++)
      sh->allocBits[w] = ~0ULL;
    sh->allocBits[w1] |= m1;
  }

  void syncOneBump(uint32_t sc) {
    SlabHeader* sh = classes[sc].activeSlab;
    if (!sh || !fastBump[sc].ptr)
      return;
    uint8_t* dataBase = (uint8_t*)sh + kSlabDataOff;
    uint32_t newBump = (uint32_t)((fastBump[sc].ptr - dataBase) / sh->slotSize);
    if (newBump > sh->bump) {
      setAllocRange(sh, sh->bump, newBump);
      size_t added = (size_t)(newBump - sh->bump) * sh->slotSize;
      bytesSinceGc += added;
      totalAllocBytes += added;
      sh->bump = newBump;
    }
  }

  void syncFastBumps() {
    for (uint32_t sc = 1; sc < kNumSizeClasses; sc++)
      syncOneBump(sc);
  }

  void installBumpSlab(uint32_t sc, SlabHeader* sh) {
    classes[sc].activeSlab = sh;
    uint8_t* dataBase = (uint8_t*)sh + kSlabDataOff;
    fastBump[sc].ptr = dataBase + (size_t)sh->bump * sh->slotSize;
    fastBump[sc].end = dataBase + (size_t)sh->capacity * sh->slotSize;
  }

  SlabHeader* acquireSlab(uint32_t sc) {
    SlabHeader* sh = nullptr;
    if (!emptySlabs.empty()) {
      sh = emptySlabs.back();
      emptySlabs.pop_back();
    } else {
      void* mem = aligned_alloc(kSlabSize, kSlabSize);
      if (!mem)
        exit(1);
      sh = (SlabHeader*)mem;
      auto it = std::lower_bound(slabs.begin(), slabs.end(), sh);
      slabs.insert(it, sh);
    }
    sh->sizeClass = sc;
    sh->slotSize = sc << 4;
    sh->capacity = (uint32_t)((kSlabSize - kSlabDataOff) / sh->slotSize);
    sh->bump = 0;
    sh->invSlotMul = (0x100000000ULL + sh->slotSize - 1) / sh->slotSize;
    memset(sh->allocBits, 0, sizeof(sh->allocBits));
    memset(sh->markBits, 0, sizeof(sh->markBits));
    return sh;
  }

  void* allocRaw(size_t bytes, uint32_t kind = HK_OBJ) {
    size_t aligned = (bytes + 15u) & ~15u;
    if (aligned < 16)
      aligned = 16;

    if (aligned <= kMaxSmallBytes) {
      uint32_t sc = (uint32_t)(aligned >> 4);
      FastBump& fb = fastBump[sc];
      if (fb.ptr + aligned <= fb.end) {
        uint8_t* p = fb.ptr;
        fb.ptr = p + aligned;
        memset(p, 0, bytes);
        ((JHeader*)p)->kind = kind;
        return p;
      }
      bool mt = gMultiThreaded.load(std::memory_order_acquire);
      if (mt)
        pthread_mutex_lock(&gHeapMutex);
      if (mt) {
        SizeClass& c = classes[sc];
        uint8_t* p = nullptr;
        if (c.activeSlab && c.activeSlab->bump < c.activeSlab->capacity) {
          SlabHeader* sh = c.activeSlab;
          uint32_t idx = sh->bump++;
          sh->allocBits[idx >> 6] |= 1ULL << (idx & 63);
          p = (uint8_t*)sh + kSlabDataOff + (size_t)idx * sh->slotSize;
        } else if (c.freeHead) {
          FreeNode* fn = c.freeHead;
          c.freeHead = fn->next;
          SlabHeader* sh = (SlabHeader*)((uintptr_t)fn & ~kSlabMask);
          uint32_t idx = fn->slotIdx;
          sh->allocBits[idx >> 6] |= 1ULL << (idx & 63);
          p = (uint8_t*)fn;
        } else {
          SlabHeader* sh = acquireSlab(sc);
          c.activeSlab = sh;
          uint32_t idx = sh->bump++;
          sh->allocBits[idx >> 6] |= 1ULL << (idx & 63);
          p = (uint8_t*)sh + kSlabDataOff + (size_t)idx * sh->slotSize;
        }
        bytesSinceGc += aligned;
        totalAllocBytes += aligned;
        pthread_mutex_unlock(&gHeapMutex);
        memset(p, 0, bytes);
        ((JHeader*)p)->kind = kind;
        return p;
      }
      syncOneBump(sc);
      if (gcEnabled && bytesSinceGc >= gcThreshold)
        collect();
      SizeClass& c = classes[sc];
      if (c.activeSlab && c.activeSlab->bump < c.activeSlab->capacity) {
        installBumpSlab(sc, c.activeSlab);
      } else if (!emptySlabs.empty() || slabs.size() < 768 || !c.freeHead) {
        installBumpSlab(sc, acquireSlab(sc));
      } else {
        FreeNode* fn = c.freeHead;
        c.freeHead = fn->next;
        SlabHeader* sh = (SlabHeader*)((uintptr_t)fn & ~kSlabMask);
        uint32_t idx = fn->slotIdx;
        sh->allocBits[idx >> 6] |= 1ULL << (idx & 63);
        bytesSinceGc += aligned;
        totalAllocBytes += aligned;
        memset(fn, 0, bytes);
        ((JHeader*)fn)->kind = kind;
        return fn;
      }
      uint8_t* p = fb.ptr;
      fb.ptr = p + aligned;
      memset(p, 0, bytes);
      ((JHeader*)p)->kind = kind;
      return p;
    }

    bool mt = gMultiThreaded.load(std::memory_order_acquire);
    if (mt)
      pthread_mutex_lock(&gHeapMutex);
    bytesSinceGc += aligned;
    totalAllocBytes += aligned;
    if (!mt && gcEnabled && bytesSinceGc >= gcThreshold)
      collect();
    void* mem = calloc(1, aligned);
    if (!mem)
      exit(1);
    ((JHeader*)mem)->kind = kLargeFlag | kind;
    largeObjs.push_back({(JHeader*)mem, aligned});
    if (mt)
      pthread_mutex_unlock(&gHeapMutex);
    return mem;
  }

  void markAddr(uintptr_t addr, std::vector<JHeader*>& wl) {
    if (addr < 4096)
      return;
    // Check small slabs first via O(log N) binary search.
    if (!slabs.empty()) {
      auto it = std::upper_bound(slabs.begin(), slabs.end(), (SlabHeader*)addr);
      if (it != slabs.begin()) {
        SlabHeader* sh = *(it - 1);
        uintptr_t base = (uintptr_t)sh;
        if (addr >= base + kSlabDataOff && addr < base + kSlabSize && sh->slotSize) {
          uint32_t idx = (uint32_t)((addr - (base + kSlabDataOff)) / sh->slotSize);
          if (idx < sh->bump) {
            uint64_t bit = 1ULL << (idx & 63);
            if ((sh->allocBits[idx >> 6] & bit) && !(sh->markBits[idx >> 6] & bit)) {
              sh->markBits[idx >> 6] |= bit;
              wl.push_back((JHeader*)(base + kSlabDataOff + (size_t)idx * sh->slotSize));
            }
          }
          return;
        }
      }
    }
    for (LargeObj& lo : largeObjs) {
      uintptr_t base = (uintptr_t)lo.ptr;
      if (addr >= base && addr < base + lo.bytes) {
        if (!(lo.ptr->kind & kMarkFlag)) {
          lo.ptr->kind |= kMarkFlag;
          wl.push_back(lo.ptr);
        }
        return;
      }
    }
  }

  static constexpr uint32_t kLargeFlag = 1u << 31;
  static constexpr uint32_t kMarkFlag = 1u << 30;

  bool isMarked(JHeader* h) const {
    if (!h)
      return false;
    if (h->kind & kLargeFlag)
      return (h->kind & kMarkFlag) != 0;
    SlabHeader* sh = (SlabHeader*)((uintptr_t)h & ~kSlabMask);
    uint32_t off = (uint32_t)((uintptr_t)h - ((uintptr_t)sh + kSlabDataOff));
    uint32_t idx = (uint32_t)(((uint64_t)off * sh->invSlotMul) >> 32);
    return (sh->markBits[idx >> 6] & (1ULL << (idx & 63))) != 0;
  }

  void markExact(JHeader* h, std::vector<JHeader*>& wl) {
    if (!h)
      return;
    if (!(h->kind & kLargeFlag)) {
      SlabHeader* sh = (SlabHeader*)((uintptr_t)h & ~kSlabMask);
      uint32_t off = (uint32_t)((uintptr_t)h - ((uintptr_t)sh + kSlabDataOff));
      uint32_t idx = (uint32_t)(((uint64_t)off * sh->invSlotMul) >> 32);
      uint64_t bit = 1ULL << (idx & 63);
      if (!(sh->markBits[idx >> 6] & bit)) {
        sh->markBits[idx >> 6] |= bit;
        wl.push_back(h);
      }
      return;
    }
    if (!(h->kind & kMarkFlag)) {
      h->kind |= kMarkFlag;
      wl.push_back(h);
    }
  }

  __attribute__((noinline)) void collect();

  void freeAll() {
    jvmShutdownAllExecutors();
    for (auto& kv : rxProgs)
      deleteRxProg(kv.second);
    rxProgs.clear();
    for (auto& nh : nativeHandles)
      if (nh.dtor && nh.ptr)
        nh.dtor(nh.ptr);
    nativeHandles.clear();
    for (SlabHeader* sh : slabs)
      free(sh);
    slabs.clear();
    emptySlabs.clear();
    for (LargeObj& lo : largeObjs)
      free(lo.ptr);
    largeObjs.clear();
    for (auto& c : classes) {
      c.freeHead = nullptr;
      c.activeSlab = nullptr;
    }
    for (auto& fb : fastBump) {
      fb.ptr = nullptr;
      fb.end = nullptr;
    }
    internedStrings.clear();
    bytesSinceGc = 0;
    gcThreshold = 32 * 1024 * 1024;
    totalAllocBytes = 0;
    gcRuns = 0;
    gSystemOut = nullptr;
    gSystemErr = nullptr;
    gSystemIn = nullptr;
    gPendingExc = nullptr;
    gCurThread = nullptr;
    gSyncStack.clear();
    gThreadRoots.clear();
    gMultiThreaded.store(false, std::memory_order_release);
    gLiveThreads.store(1, std::memory_order_release);
    pthread_mutex_lock(&gMonitorTableMtx);
    gMonitorTable.clear();
    pthread_mutex_unlock(&gMonitorTableMtx);
    memset(gIntCache, 0, sizeof(gIntCache));
    memset(gBoolCache, 0, sizeof(gBoolCache));
  }
};

static GcHeap gHeap;

static uint32_t heapKind(const JHeader* h) { return h ? (h->kind & 0xffu) : 0; }
static bool isJString(const JHeader* h) {
  uint32_t k = heapKind(h);
  return k == HK_STRING || k == HK_STRING_BOX;
}
static const char* jstrData(const JHeader* s) {
  if (!s)
    return nullptr;
  uint32_t k = heapKind(s);
  if (k == HK_STRING)
    return (const char*)(s + 1);
  if (k == HK_STRING_BOX) {
    const JHeader* inner = *(const JHeader* const*)(s + 1);
    return inner ? (const char*)(inner + 1) : "";
  }
  return nullptr;
}
static void jvmRegisterNative(JHeader* owner, void* ptr, void (*dtor)(void*)) {
  bool mt = gMultiThreaded.load(std::memory_order_acquire);
  if (mt)
    pthread_mutex_lock(&gHeapMutex);
  gHeap.nativeHandles.push_back({owner, ptr, dtor});
  if (mt)
    pthread_mutex_unlock(&gHeapMutex);
}
static void jvmEnterMultiThreaded() {
  if (gMultiThreaded.load(std::memory_order_acquire))
    return;
  pthread_mutex_lock(&gHeapMutex);
  if (!gMultiThreaded.load(std::memory_order_relaxed)) {
    gHeap.syncFastBumps();
    for (auto& fb : gHeap.fastBump) {
      fb.ptr = nullptr;
      fb.end = nullptr;
    }
    gMultiThreaded.store(true, std::memory_order_release);
  }
  pthread_mutex_unlock(&gHeapMutex);
}

static JHeader* jvmNewString(const char* s, size_t len);
static JHeader* jvmInternString(const std::string& s);
static void jvmThrowNew(const char* clsName, const std::string& msg);
static void jvmThrowObj(void* excObj);
static void jvmEnsureClinit(JvmRuntime& rt, JClass* cls);
static JVal interpret(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args);
static JVal invokeMethod(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args);

// --- Runtime class table & loader ---

static JType parseFieldType(const std::string& d, size_t& pos, uint8_t* sz = nullptr, bool* sgn = nullptr, char* raw = nullptr) {
  auto set = [&](uint8_t s, bool sg, char r) {
    if (sz)
      *sz = s;
    if (sgn)
      *sgn = sg;
    if (raw)
      *raw = r;
  };
  if (pos >= d.size())
    return set(0, false, 'V'), JT_VOID;
  char c = d[pos++];
  if (c == '[') {
    while (pos < d.size() && d[pos] == '[')
      pos++;
    if (pos < d.size() && d[pos] == 'L')
      while (pos < d.size() && d[pos] != ';')
        pos++;
    if (pos < d.size())
      pos++;
    return set(8, false, '['), JT_REF;
  }
  if (c == 'L') {
    while (pos < d.size() && d[pos] != ';')
      pos++;
    if (pos < d.size())
      pos++;
    return set(8, false, 'L'), JT_REF;
  }
  switch (c) {
  case 'B': return set(1, true, 'B'), JT_INT;
  case 'Z': return set(1, false, 'Z'), JT_INT;
  case 'C': return set(2, false, 'C'), JT_INT;
  case 'S': return set(2, true, 'S'), JT_INT;
  case 'I': return set(4, true, 'I'), JT_INT;
  case 'J': return set(8, true, 'J'), JT_LONG;
  case 'F': return set(4, true, 'F'), JT_FLOAT;
  case 'D': return set(8, true, 'D'), JT_DOUBLE;
  default: return set(0, false, 'V'), JT_VOID;
  }
}

static bool parseMethodDesc(const std::string& desc, std::vector<JType>& params, JType& ret, std::vector<char>* rawOut = nullptr) {
  if (desc.empty() || desc[0] != '(')
    return false;
  size_t pos = 1;
  while (pos < desc.size() && desc[pos] != ')') {
    char rc = 0;
    params.push_back(parseFieldType(desc, pos, nullptr, nullptr, &rc));
    if (rawOut)
      rawOut->push_back(rc);
  }
  if (pos >= desc.size() || desc[pos++] != ')')
    return false;
  ret = parseFieldType(desc, pos);
  return true;
}

// --- Self-Contained ZIP/JAR Reader & RFC 1951 DEFLATE Decompressor ---

struct BitReader {
  const uint8_t* p;
  size_t n, pos = 0;
  uint32_t bitBuf = 0;
  int bitCnt = 0;
  bool ok = true;

  uint32_t readBits(int k) {
    while (bitCnt < k) {
      if (pos >= n)
        return ok = false, 0;
      bitBuf |= (uint32_t)p[pos++] << bitCnt;
      bitCnt += 8;
    }
    uint32_t v = bitBuf & ((1u << k) - 1u);
    bitBuf >>= k;
    bitCnt -= k;
    return v;
  }
  void alignByte() {
    int drop = bitCnt & 7;
    bitBuf >>= drop;
    bitCnt -= drop;
  }
};

struct HuffTable {
  uint16_t count[16] = {};
  uint16_t symbol[288] = {};

  bool build(const uint8_t* lens, int n) {
    memset(count, 0, sizeof(count));
    for (int i = 0; i < n; i++) {
      if (lens[i] > 15)
        return false;
      count[lens[i]]++;
    }
    uint16_t offs[16] = {};
    for (int len = 1; len < 15; len++)
      offs[len + 1] = (uint16_t)(offs[len] + count[len]);
    for (int i = 0; i < n; i++)
      if (lens[i] != 0)
        symbol[offs[lens[i]]++] = (uint16_t)i;
    return true;
  }

  int decode(BitReader& br) const {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
      code |= (int)br.readBits(1);
      if (!br.ok)
        return -1;
      int c = count[len];
      if (code - c < first)
        return symbol[index + (code - first)];
      index += c;
      first = (first + c) << 1;
      code <<= 1;
    }
    br.ok = false;
    return -1;
  }
};

static bool inflateRaw(const uint8_t* src, size_t srcLen, std::vector<uint8_t>& out, size_t expectLen = 0) {
  static constexpr uint16_t kLenBase[29] = {
      3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
      35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr uint8_t kLenExtra[29] = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static constexpr uint16_t kDistBase[30] = {
      1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
      257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr uint8_t kDistExtra[30] = {
      0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
      7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  static constexpr uint8_t kClOrder[19] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

  out.clear();
  if (expectLen)
    out.reserve(expectLen);
  BitReader br{src, srcLen};

  uint32_t bfinal = 0;
  do {
    bfinal = br.readBits(1);
    uint32_t btype = br.readBits(2);
    if (!br.ok)
      return false;
    if (btype == 0) {
      br.alignByte();
      uint16_t len = (uint16_t)br.readBits(16);
      uint16_t nlen = (uint16_t)br.readBits(16);
      if (!br.ok || (uint16_t)(len ^ nlen) != 0xffffu)
        return false;
      while (len && br.bitCnt >= 8) {
        out.push_back((uint8_t)br.readBits(8));
        len--;
      }
      if (br.pos + len > br.n)
        return false;
      out.insert(out.end(), br.p + br.pos, br.p + br.pos + len);
      br.pos += len;
    } else if (btype == 1 || btype == 2) {
      HuffTable litTbl, distTbl;
      if (btype == 1) {
        uint8_t ll[288], dl[32];
        for (int i = 0; i <= 143; i++)
          ll[i] = 8;
        for (int i = 144; i <= 255; i++)
          ll[i] = 9;
        for (int i = 256; i <= 279; i++)
          ll[i] = 7;
        for (int i = 280; i <= 287; i++)
          ll[i] = 8;
        for (int i = 0; i < 32; i++)
          dl[i] = 5;
        litTbl.build(ll, 288);
        distTbl.build(dl, 32);
      } else {
        int hlit = (int)br.readBits(5) + 257;
        int hdist = (int)br.readBits(5) + 1;
        int hclen = (int)br.readBits(4) + 4;
        if (!br.ok || hlit > 286 || hdist > 30)
          return false;
        uint8_t clLens[19] = {};
        for (int i = 0; i < hclen; i++)
          clLens[kClOrder[i]] = (uint8_t)br.readBits(3);
        if (!br.ok)
          return false;
        HuffTable clTbl;
        if (!clTbl.build(clLens, 19))
          return false;
        uint8_t lengths[320] = {};
        int total = hlit + hdist;
        for (int i = 0; i < total;) {
          int sym = clTbl.decode(br);
          if (sym < 0)
            return false;
          if (sym < 16) {
            lengths[i++] = (uint8_t)sym;
          } else {
            uint8_t val = 0;
            int rep = 0;
            if (sym == 16) {
              if (i == 0)
                return false;
              val = lengths[i - 1];
              rep = 3 + (int)br.readBits(2);
            } else if (sym == 17) {
              rep = 3 + (int)br.readBits(3);
            } else {
              rep = 11 + (int)br.readBits(7);
            }
            if (!br.ok || i + rep > total)
              return false;
            while (rep--)
              lengths[i++] = val;
          }
        }
        if (!litTbl.build(lengths, hlit) || !distTbl.build(lengths + hlit, hdist))
          return false;
      }

      while (true) {
        int sym = litTbl.decode(br);
        if (sym < 0)
          return false;
        if (sym < 256) {
          out.push_back((uint8_t)sym);
        } else if (sym == 256) {
          break;
        } else if (sym <= 285) {
          int li = sym - 257;
          uint32_t length = kLenBase[li] + br.readBits(kLenExtra[li]);
          int dsym = distTbl.decode(br);
          if (!br.ok || dsym < 0 || dsym >= 30)
            return false;
          uint32_t dist = kDistBase[dsym] + br.readBits(kDistExtra[dsym]);
          if (!br.ok || dist == 0 || dist > out.size())
            return false;
          for (uint32_t k = 0; k < length; k++)
            out.push_back(out[out.size() - dist]);
        } else {
          return false;
        }
      }
    } else {
      return false;
    }
  } while (!bfinal);
  return true;
}

static uint16_t rdLE16(const uint8_t* p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t rdLE32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

struct ZipEntry {
  uint16_t method = 0;
  uint32_t compSize = 0;
  uint32_t uncompSize = 0;
  uint32_t localOff = 0;
};

struct JarArchive {
  std::string path;
  std::vector<uint8_t> data;
  std::unordered_map<std::string, ZipEntry> entries;

  bool load(const std::string& filePath) {
    path = filePath;
    FILE* f = fopen(filePath.c_str(), "rb");
    if (!f)
      return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 22) {
      fclose(f);
      return false;
    }
    data.resize((size_t)sz);
    size_t got = fread(data.data(), 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz)
      return false;

    // Locate End of Central Directory (0x06054b50).
    size_t maxBack = std::min<size_t>(data.size(), 65535 + 22);
    size_t eocd = SIZE_MAX;
    for (size_t i = data.size() - 22;; i--) {
      if (rdLE32(data.data() + i) == 0x06054b50u) {
        uint16_t cmtLen = rdLE16(data.data() + i + 20);
        if (i + 22 + cmtLen == data.size()) {
          eocd = i;
          break;
        }
      }
      if (i == data.size() - maxBack || i == 0)
        break;
    }
    if (eocd == SIZE_MAX)
      return false;

    uint16_t totalEntries = rdLE16(data.data() + eocd + 10);
    uint32_t cdOff = rdLE32(data.data() + eocd + 16);
    size_t pos = cdOff;
    for (uint16_t i = 0; i < totalEntries; i++) {
      if (pos + 46 > data.size() || rdLE32(data.data() + pos) != 0x02014b50u)
        return false;
      ZipEntry ze;
      ze.method = rdLE16(data.data() + pos + 10);
      ze.compSize = rdLE32(data.data() + pos + 20);
      ze.uncompSize = rdLE32(data.data() + pos + 24);
      uint16_t nameLen = rdLE16(data.data() + pos + 28);
      uint16_t extraLen = rdLE16(data.data() + pos + 30);
      uint16_t cmtLen = rdLE16(data.data() + pos + 32);
      ze.localOff = rdLE32(data.data() + pos + 42);
      if (pos + 46 + nameLen + extraLen + cmtLen > data.size())
        return false;
      std::string name((const char*)(data.data() + pos + 46), nameLen);
      entries[name] = ze;
      pos += 46 + nameLen + extraLen + cmtLen;
    }
    return true;
  }

  bool readEntry(const std::string& name, std::vector<uint8_t>& out) const {
    auto it = entries.find(name);
    if (it == entries.end())
      return false;
    const ZipEntry& ze = it->second;
    if ((size_t)ze.localOff + 30 > data.size() || rdLE32(data.data() + ze.localOff) != 0x04034b50u)
      return false;
    uint16_t lNameLen = rdLE16(data.data() + ze.localOff + 26);
    uint16_t lExtraLen = rdLE16(data.data() + ze.localOff + 28);
    size_t dataOff = (size_t)ze.localOff + 30 + lNameLen + lExtraLen;
    if (dataOff + ze.compSize > data.size())
      return false;
    if (ze.method == 0) {
      out.assign(data.data() + dataOff, data.data() + dataOff + ze.compSize);
      return true;
    }
    if (ze.method == 8)
      return inflateRaw(data.data() + dataOff, ze.compSize, out, ze.uncompSize);
    return false;
  }
};

static std::string parseManifestAttr(const std::vector<uint8_t>& mf, const std::string& key) {
  std::string text((const char*)mf.data(), mf.size());
  // Unfold JAR manifest continuation lines (CRLF + space or LF + space).
  std::string unfolded;
  unfolded.reserve(text.size());
  for (size_t i = 0; i < text.size(); i++) {
    if (text[i] == '\r' && i + 2 < text.size() && text[i + 1] == '\n' && text[i + 2] == ' ') {
      i += 2;
      continue;
    }
    if (text[i] == '\n' && i + 1 < text.size() && text[i + 1] == ' ') {
      i += 1;
      continue;
    }
    if (text[i] != '\r')
      unfolded.push_back(text[i]);
  }
  size_t pos = 0;
  while (pos < unfolded.size()) {
    size_t nl = unfolded.find('\n', pos);
    std::string line = nl == std::string::npos ? unfolded.substr(pos) : unfolded.substr(pos, nl - pos);
    if (line.size() > key.size() + 1 && line.compare(0, key.size(), key) == 0 && line[key.size()] == ':') {
      size_t v = key.size() + 1;
      while (v < line.size() && (line[v] == ' ' || line[v] == '\t'))
        v++;
      size_t e = line.size();
      while (e > v && (line[e - 1] == ' ' || line[e - 1] == '\t'))
        e--;
      return line.substr(v, e - v);
    }
    if (nl == std::string::npos)
      break;
    pos = nl + 1;
  }
  return "";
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

static bool parseAnnoVal(BinReader& r, const JClass& c, JAnnoVal& v) {
  if (!r.ok)
    return false;
  v.tag = r.u1();
  switch (v.tag) {
  case 'B':
  case 'C':
  case 'I':
  case 'S':
  case 'Z':
  case 'J': {
    uint16_t idx = r.u2();
    if (idx < c.cp.size())
      v.i64 = c.cp[idx].i64;
    break;
  }
  case 'F': {
    uint16_t idx = r.u2();
    if (idx < c.cp.size())
      v.f32 = c.cp[idx].f32;
    break;
  }
  case 'D': {
    uint16_t idx = r.u2();
    if (idx < c.cp.size())
      v.f64 = c.cp[idx].f64;
    break;
  }
  case 's':
  case 'c':
    v.str = c.utf8(r.u2());
    break;
  case 'e':
    v.str = c.utf8(r.u2());
    v.str2 = c.utf8(r.u2());
    break;
  case '@': {
    r.u2();
    uint16_t np = r.u2();
    for (uint16_t i = 0; i < np && r.ok; i++) {
      r.u2();
      JAnnoVal sub;
      parseAnnoVal(r, c, sub);
    }
    break;
  }
  case '[': {
    uint16_t n = r.u2();
    v.arr.resize(n);
    for (uint16_t i = 0; i < n && r.ok; i++)
      parseAnnoVal(r, c, v.arr[i]);
    break;
  }
  default:
    r.ok = false;
    return false;
  }
  return r.ok;
}

static void parseRuntimeVisibleAnnotations(BinReader& r, const JClass& c, std::vector<JAnnotation>& out) {
  uint16_t n = r.u2();
  for (uint16_t i = 0; i < n && r.ok; i++) {
    JAnnotation a;
    std::string td = c.utf8(r.u2());
    if (td.size() >= 2 && td[0] == 'L' && td.back() == ';')
      a.typeName = td.substr(1, td.size() - 2);
    else
      a.typeName = td;
    uint16_t np = r.u2();
    for (uint16_t j = 0; j < np && r.ok; j++) {
      std::string k = c.utf8(r.u2());
      JAnnoVal val;
      if (parseAnnoVal(r, c, val))
        a.values.emplace_back(std::move(k), std::move(val));
    }
    out.push_back(std::move(a));
  }
}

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
      i++;
    } else if (tag == CP_Double) {
      uint64_t b = r.u8();
      memcpy(&c.cp[i].f64, &b, 8);
      i++;
    } else if (tag == CP_Class || tag == CP_String || tag == CP_MethodType || tag == CP_Module || tag == CP_Package)
      c.cp[i].u1 = r.u2();
    else if ((tag >= CP_Fieldref && tag <= CP_NameAndType) || tag == CP_Dynamic || tag == CP_InvokeDynamic) {
      c.cp[i].u1 = r.u2();
      c.cp[i].u2 = r.u2();
    } else if (tag == CP_MethodHandle) {
      c.cp[i].u1 = r.u1();  // reference_kind
      c.cp[i].u2 = r.u2();  // reference_index
    } else
      return false;
  }
  c.flags = r.u2();
  c.isInterface = (c.flags & 0x0200u) != 0;
  c.isAbstract = (c.flags & 0x0400u) != 0 || c.isInterface;
  uint16_t thisCls = r.u2(), superCls = r.u2();
  c.name = c.className(thisCls);
  c.superName = superCls ? c.className(superCls) : "";
  for (uint16_t ni = r.u2(); ni-- && r.ok;)
    c.ifaceNames.push_back(c.className(r.u2()));

  for (uint16_t nf = r.u2(); nf-- && r.ok;) {
    JField f;
    f.flags = r.u2();
    f.name = c.utf8(r.u2());
    f.desc = c.utf8(r.u2());
    f.isStatic = (f.flags & 0x0008u) != 0;
    size_t p = 0;
    f.ty = parseFieldType(f.desc, p, &f.size, &f.isSigned);
    for (uint16_t na = r.u2(); na-- && r.ok;) {
      std::string an = c.utf8(r.u2());
      uint32_t alen = r.u4();
      size_t end = r.pos + alen;
      if (an == "ConstantValue" && alen == 2)
        f.constValIdx = r.u2();
      else if (an == "RuntimeVisibleAnnotations")
        parseRuntimeVisibleAnnotations(r, c, f.annotations);
      if (end <= r.n)
        r.pos = end;
      else
        r.ok = false;
    }
    c.fields.push_back(std::move(f));
  }

  for (uint16_t nm = r.u2(); nm-- && r.ok;) {
    JMethod m;
    m.flags = r.u2();
    m.name = c.utf8(r.u2());
    m.desc = c.utf8(r.u2());
    m.isStatic = (m.flags & 0x0008u) != 0;
    m.isAbstract = (m.flags & 0x0400u) != 0;
    m.isPrivate = (m.flags & 0x0002u) != 0;
    m.isSynchronized = (m.flags & 0x0020u) != 0;
    parseMethodDesc(m.desc, m.params, m.ret, &m.paramRaw);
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
        uint16_t exLen = r.u2();
        for (uint16_t ei = 0; ei < exLen && r.ok; ei++) {
          JExceptionHandler eh;
          eh.startPc = r.u2();
          eh.endPc = r.u2();
          eh.handlerPc = r.u2();
          eh.catchType = r.u2();
          m.exHandlers.push_back(eh);
        }
        uint16_t subAttrs = r.u2();
        for (uint16_t sa = 0; sa < subAttrs && r.ok; sa++) {
          std::string san = c.utf8(r.u2());
          uint32_t salen = r.u4();
          size_t send = r.pos + salen;
          if (san == "LineNumberTable") {
            uint16_t lntLen = r.u2();
            m.lineNumbers.reserve(lntLen);
            for (uint16_t li = 0; li < lntLen && r.ok; li++) {
              JLineNum ln;
              ln.startPc = r.u2();
              ln.line = r.u2();
              m.lineNumbers.push_back(ln);
            }
          }
          if (send <= end)
            r.pos = send;
          else
            r.ok = false;
        }
      } else if (an == "RuntimeVisibleAnnotations") {
        parseRuntimeVisibleAnnotations(r, c, m.annotations);
      }
      if (end <= r.n)
        r.pos = end;
      else
        r.ok = false;
    }
    if (m.name == "<clinit>" && m.desc == "()V" && !m.code.empty())
      c.hasClinit = true;
    c.methods.push_back(std::move(m));
  }

  // Class-level attributes (BootstrapMethods, SourceFile).
  for (uint16_t na = r.u2(); na-- && r.ok;) {
    std::string an = c.utf8(r.u2());
    uint32_t alen = r.u4();
    size_t end = r.pos + alen;
    if (an == "SourceFile" && alen == 2) {
      c.sourceFile = c.utf8(r.u2());
    } else if (an == "BootstrapMethods") {
      uint16_t nbm = r.u2();
      c.bootstrapMethods.resize(nbm);
      for (uint16_t bi = 0; bi < nbm && r.ok; bi++) {
        c.bootstrapMethods[bi].methodHandleIdx = r.u2();
        uint16_t nargs = r.u2();
        c.bootstrapMethods[bi].args.resize(nargs);
        for (uint16_t ai = 0; ai < nargs && r.ok; ai++)
          c.bootstrapMethods[bi].args[ai] = r.u2();
      }
    } else if (an == "RuntimeVisibleAnnotations") {
      parseRuntimeVisibleAnnotations(r, c, c.annotations);
    }
    if (end <= r.n)
      r.pos = end;
    else
      r.ok = false;
  }
  return r.ok;
}

struct JvmRuntime {
  std::vector<std::unique_ptr<JClass>> classes;
  std::unordered_map<std::string, JClass*> classMap;
  std::vector<std::string> classPaths;
  std::unordered_map<std::string, std::unique_ptr<JarArchive>> jarCache;
  bool jitEnabled = false;

  // Cached built-in classes.
  JClass *clsObject = nullptr, *clsString = nullptr, *clsStringBuilder = nullptr, *clsClass = nullptr;
  JClass *clsPrintStream = nullptr, *clsSystem = nullptr, *clsMath = nullptr, *clsArrays = nullptr;
  JClass *clsInteger = nullptr, *clsLong = nullptr, *clsDouble = nullptr, *clsFloat = nullptr;
  JClass *clsBoolean = nullptr, *clsCharacter = nullptr, *clsByte = nullptr, *clsShort = nullptr, *clsVoid = nullptr;
  JClass *clsPrimInt = nullptr, *clsPrimLong = nullptr, *clsPrimDouble = nullptr, *clsPrimFloat = nullptr;
  JClass *clsPrimBool = nullptr, *clsPrimChar = nullptr, *clsPrimByte = nullptr, *clsPrimShort = nullptr, *clsPrimVoid = nullptr;
  JClass *clsEnum = nullptr, *clsThread = nullptr;
  JClass *clsThrowable = nullptr, *clsException = nullptr, *clsRuntimeException = nullptr;
  JClass* clsStackTraceElement = nullptr;
  JClass *clsReflectMethod = nullptr, *clsReflectField = nullptr, *clsReflectCtor = nullptr;
  JClass *clsIterable = nullptr, *clsCollection = nullptr, *clsList = nullptr, *clsSet = nullptr;
  JClass *clsQueue = nullptr, *clsDeque = nullptr;
  JClass *clsMap = nullptr, *clsIterator = nullptr, *clsComparator = nullptr, *clsRunnable = nullptr;
  JClass *clsArrayList = nullptr, *clsItr = nullptr, *clsHashMap = nullptr, *clsHashSet = nullptr, *clsRandom = nullptr;
  JClass *clsLinkedList = nullptr, *clsArrayDeque = nullptr, *clsPriorityQueue = nullptr;
  JClass *clsTreeMap = nullptr, *clsTreeMapNode = nullptr;
  JClass *clsCollections = nullptr, *clsUnmodList = nullptr, *clsObjects = nullptr, *clsOptional = nullptr, *clsStringTokenizer = nullptr;
  JClass* clsBigInteger = nullptr;
  JClass *clsPattern = nullptr, *clsMatcher = nullptr;
  JClass *clsFile = nullptr, *clsInputStream = nullptr, *clsOutputStream = nullptr;
  JClass *clsFileInputStream = nullptr, *clsFileOutputStream = nullptr;
  JClass *clsByteArrayInputStream = nullptr, *clsByteArrayOutputStream = nullptr;
  JClass *clsReader = nullptr, *clsWriter = nullptr, *clsInputStreamReader = nullptr;
  JClass *clsFileReader = nullptr, *clsBufferedReader = nullptr, *clsFileWriter = nullptr, *clsPrintWriter = nullptr;
  // Streams & Java 8/9 collections
  JClass *clsBaseStream = nullptr, *clsStream = nullptr, *clsIntStream = nullptr, *clsLongStream = nullptr, *clsDoubleStream = nullptr;
  JClass *clsCollector = nullptr, *clsCollectors = nullptr;
  JClass *clsIntSummaryStats = nullptr, *clsLongSummaryStats = nullptr, *clsDoubleSummaryStats = nullptr;
  JClass *clsOptionalInt = nullptr, *clsOptionalLong = nullptr, *clsOptionalDouble = nullptr;
  JClass *clsMapEntry = nullptr, *clsUnmodSet = nullptr, *clsUnmodMap = nullptr;
  // Concurrency
  JClass *clsAtomicInteger = nullptr, *clsAtomicLong = nullptr, *clsAtomicBoolean = nullptr, *clsAtomicReference = nullptr;
  JClass *clsLock = nullptr, *clsReentrantLock = nullptr, *clsCondition = nullptr;
  JClass *clsCountDownLatch = nullptr, *clsSemaphore = nullptr, *clsTimeUnit = nullptr;
  JClass *clsConcurrentHashMap = nullptr, *clsBlockingQueue = nullptr, *clsArrayBlockingQueue = nullptr, *clsLinkedBlockingQueue = nullptr;
  JClass *clsCallable = nullptr, *clsFuture = nullptr, *clsExecutor = nullptr, *clsExecutorService = nullptr, *clsExecutors = nullptr;
  JClass *clsThreadPoolExec = nullptr, *clsCompletableFuture = nullptr;
  // NIO & Charsets
  JClass *clsCharset = nullptr, *clsStandardCharsets = nullptr;
  JClass *clsPath = nullptr, *clsPaths = nullptr, *clsFiles = nullptr;
  JClass *clsByteOrder = nullptr, *clsByteBuffer = nullptr;
  // java.time
  JClass *clsInstant = nullptr, *clsDuration = nullptr, *clsDayOfWeek = nullptr;
  JClass *clsLocalDate = nullptr, *clsLocalTime = nullptr, *clsLocalDateTime = nullptr;
  JClass *clsPeriod = nullptr, *clsDateTimeFormatter = nullptr;
  // BigDecimal, collections, zip, records, annotations
  JClass *clsRoundingMode = nullptr, *clsBigDecimal = nullptr;
  JClass *clsLinkedHashMap = nullptr, *clsLinkedHashMapNode = nullptr, *clsLinkedHashSet = nullptr, *clsTreeSet = nullptr;
  JClass *clsBitSet = nullptr, *clsBase64 = nullptr, *clsBase64Encoder = nullptr, *clsBase64Decoder = nullptr, *clsScanner = nullptr;
  JClass *clsCRC32 = nullptr, *clsAdler32 = nullptr, *clsGZIPInputStream = nullptr, *clsGZIPOutputStream = nullptr;
  JClass *clsRecord = nullptr, *clsAnnotation = nullptr, *clsAnnoProxy = nullptr;
  JClass* primArrCls[12] = {};
  std::vector<std::unique_ptr<JLambdaInfo>> lambdas;
  std::unordered_map<uint64_t, JLambdaInfo*> lambdaSiteMap;
  std::vector<std::unique_ptr<JRecordBsmInfo>> recordBsms;
  std::unordered_map<uint64_t, JRecordBsmInfo*> recordBsmMap;
  std::vector<std::unique_ptr<JSwitchBsmInfo>> switchBsms;
  std::unordered_map<uint64_t, JSwitchBsmInfo*> switchBsmMap;

  JvmRuntime() { initBuiltins(); }

  __attribute__((noinline)) JClass* addBuiltin(std::string_view name, JClass* super, bool isIface = false, bool allowGap = false) {
    auto c = std::make_unique<JClass>();
    c->name = std::string(name);
    c->superCls = super;
    c->superName = super ? super->name : "";
    c->isBuiltin = true;
    c->isInterface = isIface;
    c->isAbstract = isIface;
    c->clinitDone = true;
    c->layoutDone = true;
    c->gapUsed = !allowGap;
    c->instSize = super ? super->instSize : (uint32_t)sizeof(JHeader);
    if (super) {
      c->refFieldOffsets = super->refFieldOffsets;
      c->vtable = super->vtable;
      c->vtableMethods = super->vtableMethods;
    }
    JClass* ptr = c.get();
    if (super)
      super->subclasses.push_back(ptr);
    classMap[c->name] = ptr;
    classes.push_back(std::move(c));
    return ptr;
  }

  JClass* addPrimitiveBuiltin(std::string_view name) {
    JClass* c = addBuiltin(name, nullptr, false);
    c->isPrimitive = true;
    return c;
  }

  __attribute__((noinline)) void addBuiltinField(JClass* c, std::string_view nm, std::string_view desc) {
    JField f;
    f.name = std::string(nm);
    f.desc = std::string(desc);
    size_t p = 0;
    f.ty = parseFieldType(f.desc, p, &f.size, &f.isSigned);
    if (!c->gapUsed && f.size <= 4 && f.ty != JT_REF) {
      f.offset = 4;
      c->gapUsed = true;
    } else {
      uint32_t off = (c->instSize + f.size - 1u) & ~(uint32_t)(f.size - 1u);
      f.offset = off;
      c->instSize = off + f.size;
      if (f.ty == JT_REF)
        c->refFieldOffsets.push_back(f.offset);
    }
    c->fields.push_back(std::move(f));
  }

  __attribute__((noinline)) uint32_t addBuiltinStaticField(JClass* c, std::string_view nm, std::string_view desc, uint64_t initVal = 0) {
    JField f;
    f.flags = 0x0019;
    f.name = std::string(nm);
    f.desc = std::string(desc);
    f.isStatic = true;
    size_t p = 0;
    f.ty = parseFieldType(f.desc, p, &f.size, &f.isSigned);
    f.offset = (uint32_t)c->statics.size();
    c->statics.push_back(initVal);
    c->staticTypes.push_back(f.ty);
    c->fields.push_back(std::move(f));
    return f.offset;
  }

  void initBuiltins() {
    clsObject = addBuiltin("java/lang/Object", nullptr);
    clsString = addBuiltin("java/lang/String", clsObject);
    clsString->instSize = (uint32_t)(sizeof(JHeader) + sizeof(JHeader*));
    clsStringBuilder = addBuiltin("java/lang/StringBuilder", clsObject);
    clsStringBuilder->instSize = (uint32_t)(sizeof(JHeader) + sizeof(JStrBufBody));
    addBuiltin("java/lang/StringBuffer", clsObject)->instSize = clsStringBuilder->instSize;
    clsClass = addBuiltin("java/lang/Class", clsObject);
    clsClass->instSize = (uint32_t)(sizeof(JHeader) + sizeof(JClassObjBody));
    clsPrintStream = addBuiltin("java/io/PrintStream", clsObject);
    clsSystem = addBuiltin("java/lang/System", clsObject);
    clsMath = addBuiltin("java/lang/Math", clsObject);
    {
      uint64_t pi = 0, eu = 0;
      double dPi = 3.14159265358979323846, dE = 2.71828182845904523536;
      memcpy(&pi, &dPi, 8);
      memcpy(&eu, &dE, 8);
      addBuiltinStaticField(clsMath, "PI", "D", pi);
      addBuiltinStaticField(clsMath, "E", "D", eu);
    }
    clsArrays = addBuiltin("java/util/Arrays", clsObject);
    addBuiltin("java/lang/CharSequence", clsObject, true);
    addBuiltin("java/lang/Comparable", clsObject, true);
    addBuiltin("java/io/Serializable", clsObject, true);
    addBuiltin("java/lang/Cloneable", clsObject, true);
    addBuiltin("java/io/Closeable", clsObject, true);
    addBuiltin("java/lang/AutoCloseable", clsObject, true);
    addBuiltin("java/lang/Number", clsObject);

    clsPrimInt = addPrimitiveBuiltin("int");
    clsPrimLong = addPrimitiveBuiltin("long");
    clsPrimDouble = addPrimitiveBuiltin("double");
    clsPrimFloat = addPrimitiveBuiltin("float");
    clsPrimBool = addPrimitiveBuiltin("boolean");
    clsPrimChar = addPrimitiveBuiltin("char");
    clsPrimByte = addPrimitiveBuiltin("byte");
    clsPrimShort = addPrimitiveBuiltin("short");
    clsPrimVoid = addPrimitiveBuiltin("void");

    JClass* clsNumber = classMap["java/lang/Number"];
    clsInteger = addBuiltin("java/lang/Integer", clsNumber, false, true);
    addBuiltinField(clsInteger, "value", "I");
    addBuiltinStaticField(clsInteger, "TYPE", "Ljava/lang/Class;", 0);
    addBuiltinStaticField(clsInteger, "MAX_VALUE", "I", (uint64_t)(int64_t)INT32_MAX);
    addBuiltinStaticField(clsInteger, "MIN_VALUE", "I", (uint64_t)(int64_t)INT32_MIN);
    clsLong = addBuiltin("java/lang/Long", clsNumber);
    addBuiltinField(clsLong, "value", "J");
    addBuiltinStaticField(clsLong, "TYPE", "Ljava/lang/Class;", 0);
    addBuiltinStaticField(clsLong, "MAX_VALUE", "J", (uint64_t)INT64_MAX);
    addBuiltinStaticField(clsLong, "MIN_VALUE", "J", (uint64_t)INT64_MIN);
    clsDouble = addBuiltin("java/lang/Double", clsNumber);
    addBuiltinField(clsDouble, "value", "D");
    addBuiltinStaticField(clsDouble, "TYPE", "Ljava/lang/Class;", 0);
    clsFloat = addBuiltin("java/lang/Float", clsNumber, false, true);
    addBuiltinField(clsFloat, "value", "F");
    addBuiltinStaticField(clsFloat, "TYPE", "Ljava/lang/Class;", 0);
    clsBoolean = addBuiltin("java/lang/Boolean", clsObject, false, true);
    addBuiltinField(clsBoolean, "value", "Z");
    addBuiltinStaticField(clsBoolean, "TYPE", "Ljava/lang/Class;", 0);
    clsCharacter = addBuiltin("java/lang/Character", clsObject, false, true);
    addBuiltinField(clsCharacter, "value", "C");
    addBuiltinStaticField(clsCharacter, "TYPE", "Ljava/lang/Class;", 0);
    clsByte = addBuiltin("java/lang/Byte", clsNumber, false, true);
    addBuiltinField(clsByte, "value", "B");
    addBuiltinStaticField(clsByte, "TYPE", "Ljava/lang/Class;", 0);
    clsShort = addBuiltin("java/lang/Short", clsNumber, false, true);
    addBuiltinField(clsShort, "value", "S");
    addBuiltinStaticField(clsShort, "TYPE", "Ljava/lang/Class;", 0);
    clsVoid = addBuiltin("java/lang/Void", clsObject);
    addBuiltinStaticField(clsVoid, "TYPE", "Ljava/lang/Class;", 0);

    clsStackTraceElement = addBuiltin("java/lang/StackTraceElement", clsObject);
    addBuiltinField(clsStackTraceElement, "className", "Ljava/lang/String;");
    addBuiltinField(clsStackTraceElement, "methodName", "Ljava/lang/String;");
    addBuiltinField(clsStackTraceElement, "fileName", "Ljava/lang/String;");
    addBuiltinField(clsStackTraceElement, "lineNumber", "I");

    clsThrowable = addBuiltin("java/lang/Throwable", clsObject);
    addBuiltinField(clsThrowable, "detailMessage", "Ljava/lang/String;");
    addBuiltinField(clsThrowable, "stackTrace", "[Ljava/lang/StackTraceElement;");
    addBuiltinField(clsThrowable, "cause", "Ljava/lang/Throwable;");
    addBuiltinField(clsThrowable, "suppressed", "[Ljava/lang/Throwable;");
    clsException = addBuiltin("java/lang/Exception", clsThrowable);
    clsRuntimeException = addBuiltin("java/lang/RuntimeException", clsException);
    addBuiltin("java/lang/NullPointerException", clsRuntimeException);
    JClass* ioobe = addBuiltin("java/lang/IndexOutOfBoundsException", clsRuntimeException);
    addBuiltin("java/lang/ArrayIndexOutOfBoundsException", ioobe);
    addBuiltin("java/lang/StringIndexOutOfBoundsException", ioobe);
    addBuiltin("java/lang/ArithmeticException", clsRuntimeException);
    addBuiltin("java/lang/ClassCastException", clsRuntimeException);
    JClass* iae = addBuiltin("java/lang/IllegalArgumentException", clsRuntimeException);
    addBuiltin("java/lang/NumberFormatException", iae);
    addBuiltin("java/lang/IllegalThreadStateException", iae);
    addBuiltin("java/lang/NegativeArraySizeException", clsRuntimeException);
    addBuiltin("java/lang/UnsupportedOperationException", clsRuntimeException);
    addBuiltin("java/lang/IllegalStateException", clsRuntimeException);
    addBuiltin("java/lang/IllegalMonitorStateException", clsRuntimeException);
    addBuiltin("java/lang/InterruptedException", clsException);
    JClass* roe = addBuiltin("java/lang/ReflectiveOperationException", clsException);
    addBuiltin("java/lang/ClassNotFoundException", roe);
    addBuiltin("java/lang/NoSuchMethodException", roe);
    addBuiltin("java/lang/NoSuchFieldException", roe);
    addBuiltin("java/lang/InstantiationException", roe);
    addBuiltin("java/lang/IllegalAccessException", roe);
    addBuiltin("java/lang/reflect/InvocationTargetException", roe);
    JClass* ioe = addBuiltin("java/io/IOException", clsException);
    addBuiltin("java/io/FileNotFoundException", ioe);
    addBuiltin("java/nio/file/NoSuchFileException", ioe);
    addBuiltin("java/nio/file/FileAlreadyExistsException", ioe);
    addBuiltin("java/nio/BufferUnderflowException", clsRuntimeException);
    addBuiltin("java/nio/BufferOverflowException", clsRuntimeException);
    addBuiltin("java/time/DateTimeException", clsRuntimeException);
    addBuiltin("java/time/format/DateTimeParseException", classMap["java/time/DateTimeException"]);
    addBuiltin("java/util/concurrent/ExecutionException", clsException);
    addBuiltin("java/util/concurrent/CompletionException", clsRuntimeException);
    addBuiltin("java/util/concurrent/TimeoutException", clsException);
    addBuiltin("java/util/regex/PatternSyntaxException", iae);
    addBuiltin("java/lang/Error", clsThrowable);
    addBuiltin("java/lang/AssertionError", classMap["java/lang/Error"]);
    addBuiltin("java/util/NoSuchElementException", clsRuntimeException);

    clsReflectMethod = addBuiltin("java/lang/reflect/Method", clsObject);
    addBuiltinField(clsReflectMethod, "owner", "J");
    addBuiltinField(clsReflectMethod, "method", "J");
    addBuiltinField(clsReflectMethod, "accessible", "Z");

    clsReflectField = addBuiltin("java/lang/reflect/Field", clsObject);
    addBuiltinField(clsReflectField, "owner", "J");
    addBuiltinField(clsReflectField, "field", "J");
    addBuiltinField(clsReflectField, "accessible", "Z");

    clsReflectCtor = addBuiltin("java/lang/reflect/Constructor", clsObject);
    addBuiltinField(clsReflectCtor, "owner", "J");
    addBuiltinField(clsReflectCtor, "method", "J");
    addBuiltinField(clsReflectCtor, "accessible", "Z");

    clsEnum = addBuiltin("java/lang/Enum", clsObject);
    addBuiltinField(clsEnum, "name", "Ljava/lang/String;");
    addBuiltinField(clsEnum, "ordinal", "I");

    clsIterable = addBuiltin("java/lang/Iterable", clsObject, true);
    clsCollection = addBuiltin("java/util/Collection", clsObject, true);
    clsCollection->interfaces.push_back(clsIterable);
    clsList = addBuiltin("java/util/List", clsObject, true);
    clsList->interfaces.push_back(clsCollection);
    clsSet = addBuiltin("java/util/Set", clsObject, true);
    clsSet->interfaces.push_back(clsCollection);
    clsQueue = addBuiltin("java/util/Queue", clsObject, true);
    clsQueue->interfaces.push_back(clsCollection);
    clsDeque = addBuiltin("java/util/Deque", clsObject, true);
    clsDeque->interfaces.push_back(clsQueue);
    clsMap = addBuiltin("java/util/Map", clsObject, true);
    clsIterator = addBuiltin("java/util/Iterator", clsObject, true);
    clsComparator = addBuiltin("java/util/Comparator", clsObject, true);
    clsRunnable = addBuiltin("java/lang/Runnable", clsObject, true);

    clsThread = addBuiltin("java/lang/Thread", clsObject);
    clsThread->interfaces.push_back(clsRunnable);
    addBuiltinField(clsThread, "target", "Ljava/lang/Runnable;");
    addBuiltinField(clsThread, "name", "Ljava/lang/String;");
    addBuiltinField(clsThread, "handle", "J");
    addBuiltinField(clsThread, "alive", "Z");
    addBuiltinField(clsThread, "started", "Z");

    clsArrayList = addBuiltin("java/util/ArrayList", clsObject);
    clsArrayList->interfaces.push_back(clsList);
    clsArrayList->interfaces.push_back(clsSet);  // also backs HashMap.keySet()
    addBuiltinField(clsArrayList, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsArrayList, "size", "I");

    clsItr = addBuiltin("java/util/ArrayList$Itr", clsObject);
    clsItr->interfaces.push_back(clsIterator);
    addBuiltinField(clsItr, "arr", "[Ljava/lang/Object;");
    addBuiltinField(clsItr, "idx", "I");
    addBuiltinField(clsItr, "len", "I");

    clsHashMap = addBuiltin("java/util/HashMap", clsObject);
    clsHashMap->interfaces.push_back(clsMap);
    addBuiltinField(clsHashMap, "keys", "[Ljava/lang/Object;");
    addBuiltinField(clsHashMap, "vals", "[Ljava/lang/Object;");
    addBuiltinField(clsHashMap, "hashes", "[I");
    addBuiltinField(clsHashMap, "states", "[B");
    addBuiltinField(clsHashMap, "size", "I");
    addBuiltinField(clsHashMap, "used", "I");

    clsHashSet = addBuiltin("java/util/HashSet", clsObject);
    clsHashSet->interfaces.push_back(clsSet);
    addBuiltinField(clsHashSet, "map", "Ljava/util/HashMap;");

    clsRandom = addBuiltin("java/util/Random", clsObject);
    addBuiltinField(clsRandom, "seed", "J");

    clsLinkedList = addBuiltin("java/util/LinkedList", clsObject);
    clsLinkedList->interfaces.push_back(clsList);
    clsLinkedList->interfaces.push_back(clsDeque);
    addBuiltinField(clsLinkedList, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsLinkedList, "head", "I");
    addBuiltinField(clsLinkedList, "size", "I");

    clsArrayDeque = addBuiltin("java/util/ArrayDeque", clsObject);
    clsArrayDeque->interfaces.push_back(clsDeque);
    addBuiltinField(clsArrayDeque, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsArrayDeque, "head", "I");
    addBuiltinField(clsArrayDeque, "size", "I");

    clsPriorityQueue = addBuiltin("java/util/PriorityQueue", clsObject);
    clsPriorityQueue->interfaces.push_back(clsQueue);
    addBuiltinField(clsPriorityQueue, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsPriorityQueue, "comparator", "Ljava/util/Comparator;");
    addBuiltinField(clsPriorityQueue, "size", "I");

    clsTreeMapNode = addBuiltin("java/util/TreeMap$Node", clsObject);
    addBuiltinField(clsTreeMapNode, "key", "Ljava/lang/Object;");
    addBuiltinField(clsTreeMapNode, "val", "Ljava/lang/Object;");
    addBuiltinField(clsTreeMapNode, "left", "Ljava/util/TreeMap$Node;");
    addBuiltinField(clsTreeMapNode, "right", "Ljava/util/TreeMap$Node;");
    addBuiltinField(clsTreeMapNode, "height", "I");

    clsTreeMap = addBuiltin("java/util/TreeMap", clsObject);
    clsTreeMap->interfaces.push_back(clsMap);
    addBuiltinField(clsTreeMap, "root", "Ljava/util/TreeMap$Node;");
    addBuiltinField(clsTreeMap, "comparator", "Ljava/util/Comparator;");
    addBuiltinField(clsTreeMap, "size", "I");

    clsCollections = addBuiltin("java/util/Collections", clsObject);
    clsUnmodList = addBuiltin("java/util/Collections$UnmodifiableList", clsObject);
    clsUnmodList->interfaces.push_back(clsList);
    addBuiltinField(clsUnmodList, "list", "Ljava/util/List;");

    clsObjects = addBuiltin("java/util/Objects", clsObject);
    clsOptional = addBuiltin("java/util/Optional", clsObject);
    addBuiltinField(clsOptional, "value", "Ljava/lang/Object;");

    clsStringTokenizer = addBuiltin("java/util/StringTokenizer", clsObject);
    addBuiltinField(clsStringTokenizer, "str", "Ljava/lang/String;");
    addBuiltinField(clsStringTokenizer, "delim", "Ljava/lang/String;");
    addBuiltinField(clsStringTokenizer, "pos", "I");
    addBuiltinField(clsStringTokenizer, "retDelims", "Z");

    clsBigInteger = addBuiltin("java/math/BigInteger", clsNumber);
    addBuiltinField(clsBigInteger, "mag", "[I");
    addBuiltinField(clsBigInteger, "sign", "I");
    addBuiltinStaticField(clsBigInteger, "ZERO", "Ljava/math/BigInteger;", 0);
    addBuiltinStaticField(clsBigInteger, "ONE", "Ljava/math/BigInteger;", 0);
    addBuiltinStaticField(clsBigInteger, "TEN", "Ljava/math/BigInteger;", 0);

    clsPattern = addBuiltin("java/util/regex/Pattern", clsObject);
    addBuiltinField(clsPattern, "regex", "Ljava/lang/String;");
    addBuiltinField(clsPattern, "flags", "I");
    addBuiltinField(clsPattern, "prog", "J");
    addBuiltinStaticField(clsPattern, "CASE_INSENSITIVE", "I", 2);
    addBuiltinStaticField(clsPattern, "MULTILINE", "I", 8);
    addBuiltinStaticField(clsPattern, "DOTALL", "I", 32);

    clsMatcher = addBuiltin("java/util/regex/Matcher", clsObject);
    addBuiltinField(clsMatcher, "pattern", "Ljava/util/regex/Pattern;");
    addBuiltinField(clsMatcher, "input", "Ljava/lang/String;");
    addBuiltinField(clsMatcher, "starts", "[I");
    addBuiltinField(clsMatcher, "ends", "[I");
    addBuiltinField(clsMatcher, "searchPos", "I");
    addBuiltinField(clsMatcher, "matched", "Z");

    clsFile = addBuiltin("java/io/File", clsObject);
    addBuiltinField(clsFile, "path", "Ljava/lang/String;");
    clsInputStream = addBuiltin("java/io/InputStream", clsObject);
    clsOutputStream = addBuiltin("java/io/OutputStream", clsObject);
    clsFileInputStream = addBuiltin("java/io/FileInputStream", clsInputStream);
    addBuiltinField(clsFileInputStream, "fp", "J");
    clsFileOutputStream = addBuiltin("java/io/FileOutputStream", clsOutputStream);
    addBuiltinField(clsFileOutputStream, "fp", "J");
    clsByteArrayInputStream = addBuiltin("java/io/ByteArrayInputStream", clsInputStream);
    addBuiltinField(clsByteArrayInputStream, "buf", "[B");
    addBuiltinField(clsByteArrayInputStream, "pos", "I");
    addBuiltinField(clsByteArrayInputStream, "count", "I");
    clsByteArrayOutputStream = addBuiltin("java/io/ByteArrayOutputStream", clsOutputStream);
    addBuiltinField(clsByteArrayOutputStream, "buf", "[B");
    addBuiltinField(clsByteArrayOutputStream, "count", "I");
    clsReader = addBuiltin("java/io/Reader", clsObject);
    clsWriter = addBuiltin("java/io/Writer", clsObject);
    clsInputStreamReader = addBuiltin("java/io/InputStreamReader", clsReader);
    addBuiltinField(clsInputStreamReader, "in", "Ljava/io/InputStream;");
    clsFileReader = addBuiltin("java/io/FileReader", clsInputStreamReader);
    clsBufferedReader = addBuiltin("java/io/BufferedReader", clsReader);
    addBuiltinField(clsBufferedReader, "in", "Ljava/io/Reader;");
    clsFileWriter = addBuiltin("java/io/FileWriter", clsWriter);
    addBuiltinField(clsFileWriter, "fp", "J");
    clsPrintWriter = addBuiltin("java/io/PrintWriter", clsWriter);
    addBuiltinField(clsPrintWriter, "out", "Ljava/lang/Object;");
    addBuiltinField(clsPrintWriter, "fp", "J");
    addBuiltinField(clsPrintWriter, "ownsFp", "Z");

    // Functional interfaces
    for (const char* fi : {
             "java/util/function/Predicate", "java/util/function/Function", "java/util/function/UnaryOperator",
             "java/util/function/Consumer", "java/util/function/Supplier", "java/util/function/BiFunction",
             "java/util/function/BinaryOperator", "java/util/function/BiConsumer", "java/util/function/BiPredicate",
             "java/util/function/ToIntFunction", "java/util/function/ToLongFunction", "java/util/function/ToDoubleFunction",
             "java/util/function/IntFunction", "java/util/function/LongFunction", "java/util/function/DoubleFunction",
             "java/util/function/IntPredicate", "java/util/function/LongPredicate", "java/util/function/DoublePredicate",
             "java/util/function/IntUnaryOperator", "java/util/function/LongUnaryOperator", "java/util/function/DoubleUnaryOperator",
             "java/util/function/IntBinaryOperator", "java/util/function/LongBinaryOperator", "java/util/function/DoubleBinaryOperator",
             "java/util/function/IntConsumer", "java/util/function/LongConsumer", "java/util/function/DoubleConsumer",
             "java/util/function/IntSupplier", "java/util/function/LongSupplier", "java/util/function/DoubleSupplier",
             "java/util/function/IntToLongFunction", "java/util/function/IntToDoubleFunction",
             "java/util/function/LongToIntFunction", "java/util/function/LongToDoubleFunction",
             "java/util/function/DoubleToIntFunction", "java/util/function/DoubleToLongFunction",
             "java/util/function/ObjIntConsumer", "java/util/function/ObjLongConsumer", "java/util/function/ObjDoubleConsumer"})
      addBuiltin(fi, clsObject, true);

    // java.util.stream + Collectors + OptionalInt/Long/Double + SummaryStatistics
    clsBaseStream = addBuiltin("java/util/stream/BaseStream", clsObject, true);
    clsBaseStream->interfaces.push_back(classMap["java/lang/AutoCloseable"]);
    auto initStreamFields = [&](JClass* sc) {
      addBuiltinField(sc, "prev", "Ljava/lang/Object;");
      addBuiltinField(sc, "srcObj", "Ljava/lang/Object;");
      addBuiltinField(sc, "fn1", "Ljava/lang/Object;");
      addBuiltinField(sc, "fn2", "Ljava/lang/Object;");
      addBuiltinField(sc, "param1", "J");
      addBuiltinField(sc, "param2", "J");
      addBuiltinField(sc, "opKind", "I");
      addBuiltinField(sc, "elemKind", "I");
    };
    clsStream = addBuiltin("java/util/stream/Stream", clsObject);
    clsStream->interfaces.push_back(clsBaseStream);
    initStreamFields(clsStream);
    clsIntStream = addBuiltin("java/util/stream/IntStream", clsObject);
    clsIntStream->interfaces.push_back(clsBaseStream);
    initStreamFields(clsIntStream);
    clsLongStream = addBuiltin("java/util/stream/LongStream", clsObject);
    clsLongStream->interfaces.push_back(clsBaseStream);
    initStreamFields(clsLongStream);
    clsDoubleStream = addBuiltin("java/util/stream/DoubleStream", clsObject);
    clsDoubleStream->interfaces.push_back(clsBaseStream);
    initStreamFields(clsDoubleStream);

    clsCollector = addBuiltin("java/util/stream/Collector", clsObject);
    addBuiltinField(clsCollector, "fn1", "Ljava/lang/Object;");
    addBuiltinField(clsCollector, "fn2", "Ljava/lang/Object;");
    addBuiltinField(clsCollector, "fn3", "Ljava/lang/Object;");
    addBuiltinField(clsCollector, "downstream", "Ljava/util/stream/Collector;");
    addBuiltinField(clsCollector, "delim", "Ljava/lang/String;");
    addBuiltinField(clsCollector, "prefix", "Ljava/lang/String;");
    addBuiltinField(clsCollector, "suffix", "Ljava/lang/String;");
    addBuiltinField(clsCollector, "kind", "I");
    clsCollectors = addBuiltin("java/util/stream/Collectors", clsObject);

    clsIntSummaryStats = addBuiltin("java/util/IntSummaryStatistics", clsObject);
    addBuiltinField(clsIntSummaryStats, "count", "J");
    addBuiltinField(clsIntSummaryStats, "sum", "J");
    addBuiltinField(clsIntSummaryStats, "min", "I");
    addBuiltinField(clsIntSummaryStats, "max", "I");
    clsLongSummaryStats = addBuiltin("java/util/LongSummaryStatistics", clsObject);
    addBuiltinField(clsLongSummaryStats, "count", "J");
    addBuiltinField(clsLongSummaryStats, "sum", "J");
    addBuiltinField(clsLongSummaryStats, "min", "J");
    addBuiltinField(clsLongSummaryStats, "max", "J");
    clsDoubleSummaryStats = addBuiltin("java/util/DoubleSummaryStatistics", clsObject);
    addBuiltinField(clsDoubleSummaryStats, "count", "J");
    addBuiltinField(clsDoubleSummaryStats, "sum", "D");
    addBuiltinField(clsDoubleSummaryStats, "min", "D");
    addBuiltinField(clsDoubleSummaryStats, "max", "D");

    clsOptionalInt = addBuiltin("java/util/OptionalInt", clsObject);
    addBuiltinField(clsOptionalInt, "value", "I");
    addBuiltinField(clsOptionalInt, "present", "Z");
    clsOptionalLong = addBuiltin("java/util/OptionalLong", clsObject);
    addBuiltinField(clsOptionalLong, "value", "J");
    addBuiltinField(clsOptionalLong, "present", "Z");
    clsOptionalDouble = addBuiltin("java/util/OptionalDouble", clsObject);
    addBuiltinField(clsOptionalDouble, "value", "D");
    addBuiltinField(clsOptionalDouble, "present", "Z");

    clsMapEntry = addBuiltin("java/util/Map$Entry", clsObject);
    addBuiltinField(clsMapEntry, "key", "Ljava/lang/Object;");
    addBuiltinField(clsMapEntry, "val", "Ljava/lang/Object;");
    clsUnmodSet = addBuiltin("java/util/Collections$UnmodifiableSet", clsObject);
    clsUnmodSet->interfaces.push_back(clsSet);
    addBuiltinField(clsUnmodSet, "set", "Ljava/util/Set;");
    clsUnmodMap = addBuiltin("java/util/Collections$UnmodifiableMap", clsObject);
    clsUnmodMap->interfaces.push_back(clsMap);
    addBuiltinField(clsUnmodMap, "map", "Ljava/util/Map;");

    // java.util.concurrent
    clsAtomicInteger = addBuiltin("java/util/concurrent/atomic/AtomicInteger", clsNumber);
    addBuiltinField(clsAtomicInteger, "value", "I");
    clsAtomicLong = addBuiltin("java/util/concurrent/atomic/AtomicLong", clsNumber);
    addBuiltinField(clsAtomicLong, "value", "J");
    clsAtomicBoolean = addBuiltin("java/util/concurrent/atomic/AtomicBoolean", clsObject);
    addBuiltinField(clsAtomicBoolean, "value", "I");
    clsAtomicReference = addBuiltin("java/util/concurrent/atomic/AtomicReference", clsObject);
    addBuiltinField(clsAtomicReference, "value", "Ljava/lang/Object;");

    clsLock = addBuiltin("java/util/concurrent/locks/Lock", clsObject, true);
    clsReentrantLock = addBuiltin("java/util/concurrent/locks/ReentrantLock", clsObject);
    clsReentrantLock->interfaces.push_back(clsLock);
    addBuiltinField(clsReentrantLock, "state", "J");
    clsCondition = addBuiltin("java/util/concurrent/locks/Condition", clsObject);
    addBuiltinField(clsCondition, "lockObj", "Ljava/util/concurrent/locks/ReentrantLock;");
    addBuiltinField(clsCondition, "cv", "J");

    clsCountDownLatch = addBuiltin("java/util/concurrent/CountDownLatch", clsObject);
    addBuiltinField(clsCountDownLatch, "state", "J");
    clsSemaphore = addBuiltin("java/util/concurrent/Semaphore", clsObject);
    addBuiltinField(clsSemaphore, "state", "J");
    clsTimeUnit = addBuiltin("java/util/concurrent/TimeUnit", clsEnum);
    addBuiltinStaticField(clsTimeUnit, "NANOSECONDS", "Ljava/util/concurrent/TimeUnit;", 0);
    addBuiltinStaticField(clsTimeUnit, "MICROSECONDS", "Ljava/util/concurrent/TimeUnit;", 0);
    addBuiltinStaticField(clsTimeUnit, "MILLISECONDS", "Ljava/util/concurrent/TimeUnit;", 0);
    addBuiltinStaticField(clsTimeUnit, "SECONDS", "Ljava/util/concurrent/TimeUnit;", 0);
    addBuiltinStaticField(clsTimeUnit, "MINUTES", "Ljava/util/concurrent/TimeUnit;", 0);
    addBuiltinStaticField(clsTimeUnit, "HOURS", "Ljava/util/concurrent/TimeUnit;", 0);
    addBuiltinStaticField(clsTimeUnit, "DAYS", "Ljava/util/concurrent/TimeUnit;", 0);

    addBuiltin("java/util/concurrent/ConcurrentMap", clsObject, true)->interfaces.push_back(clsMap);
    clsConcurrentHashMap = addBuiltin("java/util/concurrent/ConcurrentHashMap", clsObject);
    clsConcurrentHashMap->interfaces.push_back(classMap["java/util/concurrent/ConcurrentMap"]);
    clsConcurrentHashMap->interfaces.push_back(clsMap);
    addBuiltinField(clsConcurrentHashMap, "inner", "Ljava/util/HashMap;");
    addBuiltinField(clsConcurrentHashMap, "mtx", "J");

    clsBlockingQueue = addBuiltin("java/util/concurrent/BlockingQueue", clsObject, true);
    clsBlockingQueue->interfaces.push_back(clsQueue);
    clsArrayBlockingQueue = addBuiltin("java/util/concurrent/ArrayBlockingQueue", clsObject);
    clsArrayBlockingQueue->interfaces.push_back(clsBlockingQueue);
    addBuiltinField(clsArrayBlockingQueue, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsArrayBlockingQueue, "state", "J");
    addBuiltinField(clsArrayBlockingQueue, "head", "I");
    addBuiltinField(clsArrayBlockingQueue, "size", "I");
    addBuiltinField(clsArrayBlockingQueue, "cap", "I");
    clsLinkedBlockingQueue = addBuiltin("java/util/concurrent/LinkedBlockingQueue", clsObject);
    clsLinkedBlockingQueue->interfaces.push_back(clsBlockingQueue);
    addBuiltinField(clsLinkedBlockingQueue, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsLinkedBlockingQueue, "state", "J");
    addBuiltinField(clsLinkedBlockingQueue, "head", "I");
    addBuiltinField(clsLinkedBlockingQueue, "size", "I");
    addBuiltinField(clsLinkedBlockingQueue, "cap", "I");

    clsCallable = addBuiltin("java/util/concurrent/Callable", clsObject, true);
    clsFuture = addBuiltin("java/util/concurrent/Future", clsObject, true);
    addBuiltin("java/util/concurrent/CompletionStage", clsObject, true);
    clsExecutor = addBuiltin("java/util/concurrent/Executor", clsObject, true);
    clsExecutorService = addBuiltin("java/util/concurrent/ExecutorService", clsObject, true);
    clsExecutorService->interfaces.push_back(clsExecutor);
    clsExecutors = addBuiltin("java/util/concurrent/Executors", clsObject);
    clsThreadPoolExec = addBuiltin("java/util/concurrent/ThreadPoolExecutor", clsObject);
    clsThreadPoolExec->interfaces.push_back(clsExecutorService);
    addBuiltinField(clsThreadPoolExec, "state", "J");
    clsCompletableFuture = addBuiltin("java/util/concurrent/CompletableFuture", clsObject);
    clsCompletableFuture->interfaces.push_back(clsFuture);
    clsCompletableFuture->interfaces.push_back(classMap["java/util/concurrent/CompletionStage"]);
    addBuiltinField(clsCompletableFuture, "result", "Ljava/lang/Object;");
    addBuiltinField(clsCompletableFuture, "exception", "Ljava/lang/Throwable;");
    addBuiltinField(clsCompletableFuture, "state", "J");

    // java.nio.charset, java.nio.file, java.nio.ByteBuffer
    clsCharset = addBuiltin("java/nio/charset/Charset", clsObject);
    addBuiltinField(clsCharset, "name", "Ljava/lang/String;");
    clsStandardCharsets = addBuiltin("java/nio/charset/StandardCharsets", clsObject);
    addBuiltinStaticField(clsStandardCharsets, "UTF_8", "Ljava/nio/charset/Charset;", 0);
    addBuiltinStaticField(clsStandardCharsets, "US_ASCII", "Ljava/nio/charset/Charset;", 0);
    addBuiltinStaticField(clsStandardCharsets, "ISO_8859_1", "Ljava/nio/charset/Charset;", 0);

    clsPath = addBuiltin("java/nio/file/Path", clsObject);
    addBuiltinField(clsPath, "path", "Ljava/lang/String;");
    clsPaths = addBuiltin("java/nio/file/Paths", clsObject);
    clsFiles = addBuiltin("java/nio/file/Files", clsObject);
    addBuiltin("java/nio/file/OpenOption", clsObject, true);
    addBuiltin("java/nio/file/LinkOption", clsObject, true);
    addBuiltin("java/nio/file/CopyOption", clsObject, true);
    addBuiltin("java/nio/file/StandardCopyOption", clsEnum);
    addBuiltin("java/nio/file/StandardOpenOption", clsEnum);
    addBuiltin("java/nio/file/attribute/FileAttribute", clsObject, true);

    clsByteOrder = addBuiltin("java/nio/ByteOrder", clsObject);
    addBuiltinField(clsByteOrder, "name", "Ljava/lang/String;");
    addBuiltinField(clsByteOrder, "bigEndian", "Z");
    addBuiltinStaticField(clsByteOrder, "BIG_ENDIAN", "Ljava/nio/ByteOrder;", 0);
    addBuiltinStaticField(clsByteOrder, "LITTLE_ENDIAN", "Ljava/nio/ByteOrder;", 0);
    clsByteBuffer = addBuiltin("java/nio/ByteBuffer", clsObject);
    addBuiltinField(clsByteBuffer, "hb", "[B");
    addBuiltinField(clsByteBuffer, "pos", "I");
    addBuiltinField(clsByteBuffer, "lim", "I");
    addBuiltinField(clsByteBuffer, "cap", "I");
    addBuiltinField(clsByteBuffer, "mark", "I");
    addBuiltinField(clsByteBuffer, "bigEndian", "Z");

    // java.time
    addBuiltin("java/time/temporal/TemporalAccessor", clsObject, true);
    addBuiltin("java/time/temporal/Temporal", clsObject, true)->interfaces.push_back(classMap["java/time/temporal/TemporalAccessor"]);
    addBuiltin("java/time/temporal/TemporalAmount", clsObject, true);
    clsInstant = addBuiltin("java/time/Instant", clsObject);
    clsInstant->interfaces.push_back(classMap["java/time/temporal/Temporal"]);
    addBuiltinField(clsInstant, "seconds", "J");
    addBuiltinField(clsInstant, "nanos", "I");
    addBuiltinStaticField(clsInstant, "EPOCH", "Ljava/time/Instant;", 0);

    clsDuration = addBuiltin("java/time/Duration", clsObject);
    clsDuration->interfaces.push_back(classMap["java/time/temporal/TemporalAmount"]);
    addBuiltinField(clsDuration, "seconds", "J");
    addBuiltinField(clsDuration, "nanos", "I");
    addBuiltinStaticField(clsDuration, "ZERO", "Ljava/time/Duration;", 0);

    clsDayOfWeek = addBuiltin("java/time/DayOfWeek", clsEnum);
    for (const char* dw : {"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"})
      addBuiltinStaticField(clsDayOfWeek, dw, "Ljava/time/DayOfWeek;", 0);

    clsLocalDate = addBuiltin("java/time/LocalDate", clsObject);
    clsLocalDate->interfaces.push_back(classMap["java/time/temporal/Temporal"]);
    addBuiltinField(clsLocalDate, "year", "I");
    addBuiltinField(clsLocalDate, "month", "I");
    addBuiltinField(clsLocalDate, "day", "I");

    clsLocalTime = addBuiltin("java/time/LocalTime", clsObject);
    clsLocalTime->interfaces.push_back(classMap["java/time/temporal/Temporal"]);
    addBuiltinField(clsLocalTime, "hour", "I");
    addBuiltinField(clsLocalTime, "minute", "I");
    addBuiltinField(clsLocalTime, "second", "I");
    addBuiltinField(clsLocalTime, "nano", "I");

    clsLocalDateTime = addBuiltin("java/time/LocalDateTime", clsObject);
    clsLocalDateTime->interfaces.push_back(classMap["java/time/temporal/Temporal"]);
    addBuiltinField(clsLocalDateTime, "year", "I");
    addBuiltinField(clsLocalDateTime, "month", "I");
    addBuiltinField(clsLocalDateTime, "day", "I");
    addBuiltinField(clsLocalDateTime, "hour", "I");
    addBuiltinField(clsLocalDateTime, "minute", "I");
    addBuiltinField(clsLocalDateTime, "second", "I");
    addBuiltinField(clsLocalDateTime, "nano", "I");

    clsPeriod = addBuiltin("java/time/Period", clsObject);
    clsPeriod->interfaces.push_back(classMap["java/time/temporal/TemporalAmount"]);
    addBuiltinField(clsPeriod, "years", "I");
    addBuiltinField(clsPeriod, "months", "I");
    addBuiltinField(clsPeriod, "days", "I");
    addBuiltinStaticField(clsPeriod, "ZERO", "Ljava/time/Period;", 0);

    clsDateTimeFormatter = addBuiltin("java/time/format/DateTimeFormatter", clsObject);
    addBuiltinField(clsDateTimeFormatter, "pattern", "Ljava/lang/String;");
    addBuiltinField(clsDateTimeFormatter, "kind", "I");
    addBuiltinStaticField(clsDateTimeFormatter, "ISO_LOCAL_DATE", "Ljava/time/format/DateTimeFormatter;", 0);
    addBuiltinStaticField(clsDateTimeFormatter, "ISO_LOCAL_TIME", "Ljava/time/format/DateTimeFormatter;", 0);
    addBuiltinStaticField(clsDateTimeFormatter, "ISO_LOCAL_DATE_TIME", "Ljava/time/format/DateTimeFormatter;", 0);

    // BigDecimal + RoundingMode
    clsRoundingMode = addBuiltin("java/math/RoundingMode", clsEnum);
    for (const char* rm : {"UP", "DOWN", "CEILING", "FLOOR", "HALF_UP", "HALF_DOWN", "HALF_EVEN", "UNNECESSARY"})
      addBuiltinStaticField(clsRoundingMode, rm, "Ljava/math/RoundingMode;", 0);
    clsBigDecimal = addBuiltin("java/math/BigDecimal", clsNumber);
    addBuiltinField(clsBigDecimal, "intVal", "Ljava/math/BigInteger;");
    addBuiltinField(clsBigDecimal, "scale", "I");
    addBuiltinStaticField(clsBigDecimal, "ZERO", "Ljava/math/BigDecimal;", 0);
    addBuiltinStaticField(clsBigDecimal, "ONE", "Ljava/math/BigDecimal;", 0);
    addBuiltinStaticField(clsBigDecimal, "TEN", "Ljava/math/BigDecimal;", 0);

    // LinkedHashMap, LinkedHashSet, TreeSet, BitSet, Base64, Scanner
    clsLinkedHashMapNode = addBuiltin("java/util/LinkedHashMap$Entry", clsObject);
    addBuiltinField(clsLinkedHashMapNode, "key", "Ljava/lang/Object;");
    addBuiltinField(clsLinkedHashMapNode, "val", "Ljava/lang/Object;");
    addBuiltinField(clsLinkedHashMapNode, "prev", "Ljava/util/LinkedHashMap$Entry;");
    addBuiltinField(clsLinkedHashMapNode, "next", "Ljava/util/LinkedHashMap$Entry;");
    clsLinkedHashMap = addBuiltin("java/util/LinkedHashMap", clsObject);
    clsLinkedHashMap->interfaces.push_back(clsMap);
    addBuiltinField(clsLinkedHashMap, "map", "Ljava/util/HashMap;");
    addBuiltinField(clsLinkedHashMap, "head", "Ljava/util/LinkedHashMap$Entry;");
    addBuiltinField(clsLinkedHashMap, "tail", "Ljava/util/LinkedHashMap$Entry;");

    clsLinkedHashSet = addBuiltin("java/util/LinkedHashSet", clsObject);
    clsLinkedHashSet->interfaces.push_back(clsSet);
    addBuiltinField(clsLinkedHashSet, "map", "Ljava/util/LinkedHashMap;");

    clsTreeSet = addBuiltin("java/util/TreeSet", clsObject);
    clsTreeSet->interfaces.push_back(clsSet);
    addBuiltinField(clsTreeSet, "map", "Ljava/util/TreeMap;");

    clsBitSet = addBuiltin("java/util/BitSet", clsObject);
    addBuiltinField(clsBitSet, "words", "[J");

    clsBase64 = addBuiltin("java/util/Base64", clsObject);
    clsBase64Encoder = addBuiltin("java/util/Base64$Encoder", clsObject);
    addBuiltinField(clsBase64Encoder, "isUrl", "Z");
    addBuiltinField(clsBase64Encoder, "doPad", "Z");
    clsBase64Decoder = addBuiltin("java/util/Base64$Decoder", clsObject);
    addBuiltinField(clsBase64Decoder, "isUrl", "Z");

    clsScanner = addBuiltin("java/util/Scanner", clsObject);
    clsScanner->interfaces.push_back(clsIterator);
    clsScanner->interfaces.push_back(classMap["java/lang/AutoCloseable"]);
    addBuiltinField(clsScanner, "src", "Ljava/lang/String;");
    addBuiltinField(clsScanner, "delim", "Ljava/lang/String;");
    addBuiltinField(clsScanner, "pos", "I");

    // java.util.zip
    addBuiltin("java/util/zip/Checksum", clsObject, true);
    clsCRC32 = addBuiltin("java/util/zip/CRC32", clsObject);
    clsCRC32->interfaces.push_back(classMap["java/util/zip/Checksum"]);
    addBuiltinField(clsCRC32, "crc", "I");
    clsAdler32 = addBuiltin("java/util/zip/Adler32", clsObject);
    clsAdler32->interfaces.push_back(classMap["java/util/zip/Checksum"]);
    addBuiltinField(clsAdler32, "adler", "I");
    clsGZIPInputStream = addBuiltin("java/util/zip/GZIPInputStream", clsInputStream);
    addBuiltinField(clsGZIPInputStream, "buf", "[B");
    addBuiltinField(clsGZIPInputStream, "in", "Ljava/io/InputStream;");
    addBuiltinField(clsGZIPInputStream, "pos", "I");
    addBuiltinField(clsGZIPInputStream, "count", "I");
    clsGZIPOutputStream = addBuiltin("java/util/zip/GZIPOutputStream", clsOutputStream);
    addBuiltinField(clsGZIPOutputStream, "buf", "[B");
    addBuiltinField(clsGZIPOutputStream, "out", "Ljava/io/OutputStream;");
    addBuiltinField(clsGZIPOutputStream, "count", "I");
    addBuiltinField(clsGZIPOutputStream, "finished", "Z");

    // Records & Annotations
    clsRecord = addBuiltin("java/lang/Record", clsObject);
    clsAnnotation = addBuiltin("java/lang/annotation/Annotation", clsObject, true);
    clsAnnoProxy = addBuiltin("java/lang/annotation/$Proxy", clsObject);
    clsAnnoProxy->interfaces.push_back(clsAnnotation);
    addBuiltinField(clsAnnoProxy, "typeCls", "J");
    addBuiltinField(clsAnnoProxy, "annoPtr", "J");

    for (uint8_t a = 4; a <= 11; a++)
      primArrCls[a] = resolveArrayClass(atypeArrayName(a));
  }

  JarArchive* getJar(const std::string& path) {
    auto it = jarCache.find(path);
    if (it != jarCache.end())
      return it->second.get();
    auto jar = std::make_unique<JarArchive>();
    if (!jar->load(path)) {
      jarCache[path] = nullptr;
      return nullptr;
    }
    JarArchive* ptr = jar.get();
    jarCache[path] = std::move(jar);
    return ptr;
  }

  static bool isJarPath(const std::string& p) {
    if (p.size() >= 4) {
      std::string ext = p.substr(p.size() - 4);
      if (ext == ".jar" || ext == ".zip" || ext == ".JAR" || ext == ".ZIP")
        return true;
    }
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode))
      return true;
    return false;
  }

  void addClassPath(const std::string& cp) {
    size_t pos = 0;
    while (pos <= cp.size()) {
      size_t col = cp.find(':', pos);
      std::string dir = col == std::string::npos ? cp.substr(pos) : cp.substr(pos, col - pos);
      if (!dir.empty() && std::find(classPaths.begin(), classPaths.end(), dir) == classPaths.end()) {
        classPaths.push_back(dir);
        if (isJarPath(dir))
          getJar(dir);
      }
      if (col == std::string::npos)
        break;
      pos = col + 1;
    }
  }

  void finalizeLayout(JClass* c) {
    if (!c || c->layoutDone)
      return;
    c->layoutDone = true;
    if (!c->superName.empty()) {
      c->superCls = resolveClass(c->superName);
      if (!c->superCls)
        c->superCls = clsObject;
    } else if (c != clsObject)
      c->superCls = clsObject;

    if (c->superCls) {
      finalizeLayout(c->superCls);
      c->superCls->subclasses.push_back(c);
    }
    for (const std::string& iname : c->ifaceNames) {
      JClass* ic = resolveClass(iname);
      if (!ic)
        ic = addBuiltin(iname, clsObject, true);
      else
        finalizeLayout(ic);
      c->interfaces.push_back(ic);
      ic->subclasses.push_back(c);
    }

    uint32_t off = c->superCls ? c->superCls->instSize : (uint32_t)sizeof(JHeader);
    c->gapUsed = c->superCls && c->superCls != clsObject ? c->superCls->gapUsed : false;
    if (c->superCls)
      c->refFieldOffsets = c->superCls->refFieldOffsets;

    for (JField& f : c->fields) {
      if (f.isStatic) {
        f.offset = (uint32_t)c->statics.size();
        uint64_t initVal = 0;
        if (f.constValIdx && f.constValIdx < c->cp.size()) {
          const CpEntry& ce = c->cp[f.constValIdx];
          if (ce.tag == CP_Integer)
            initVal = (uint64_t)(int64_t)(int32_t)ce.i64;
          else if (ce.tag == CP_Long)
            initVal = (uint64_t)ce.i64;
          else if (ce.tag == CP_Float) {
            uint32_t b = 0;
            memcpy(&b, &ce.f32, 4);
            initVal = b;
          } else if (ce.tag == CP_Double)
            memcpy(&initVal, &ce.f64, 8);
          else if (ce.tag == CP_String)
            initVal = (uint64_t)(uintptr_t)jvmInternString(c->utf8((uint16_t)ce.u1));
        }
        c->statics.push_back(initVal);
        c->staticTypes.push_back(f.ty);
      } else if (!c->gapUsed && f.size <= 4 && f.ty != JT_REF) {
        f.offset = 4;
        c->gapUsed = true;
      } else {
        off = (off + f.size - 1u) & ~(uint32_t)(f.size - 1u);
        f.offset = off;
        off += f.size;
        if (f.ty == JT_REF)
          c->refFieldOffsets.push_back(f.offset);
      }
    }
    c->instSize = (off + 7u) & ~7u;

    // Build vtable inheriting from superclass and default interface methods.
    if (c->superCls) {
      c->vtable = c->superCls->vtable;
      c->vtableMethods = c->superCls->vtableMethods;
    }
    auto addVtableMethod = [&](JMethod& m, JClass* owner, bool overrideExisting) {
      for (uint32_t i = 0; i < c->vtable.size(); i++) {
        if (c->vtable[i].name == m.name && c->vtable[i].desc == m.desc) {
          bool moreSpecific = !overrideExisting && c->vtable[i].owner && c->vtable[i].owner->isInterface &&
                              owner && owner != c->vtable[i].owner && isAssignableFrom(c->vtable[i].owner, owner);
          if (overrideExisting || moreSpecific) {
            c->vtable[i].method = &m;
            c->vtable[i].owner = owner;
            c->vtableMethods[i] = m.isAbstract ? nullptr : &m;
            m.vtableIdx = i;
          }
          return;
        }
      }
      m.vtableIdx = (uint32_t)c->vtable.size();
      c->vtable.push_back({m.name, m.desc, &m, owner});
      c->vtableMethods.push_back(m.isAbstract ? nullptr : &m);
    };
    for (JClass* ic : c->interfaces) {
      for (VTableEntry& ve : ic->vtable)
        if (ve.method && !ve.method->isAbstract && !ve.method->code.empty())
          addVtableMethod(*ve.method, ve.owner, false);
    }
    for (JMethod& m : c->methods) {
      m.owner = c;
      if (m.isStatic || m.isPrivate || m.name == "<init>" || m.name == "<clinit>")
        continue;
      addVtableMethod(m, c, true);
    }
  }

  JClass* loadBytes(const uint8_t* data, size_t len) {
    auto cls = std::make_unique<JClass>();
    if (!parseClassFile(data, len, *cls))
      return nullptr;
    if (auto it = classMap.find(cls->name); it != classMap.end())
      return it->second;
    JClass* ptr = cls.get();
    classMap[ptr->name] = ptr;
    classes.push_back(std::move(cls));
    finalizeLayout(ptr);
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

  JClass* resolveArrayClass(const std::string& name) {
    if (auto it = classMap.find(name); it != classMap.end())
      return it->second;
    auto c = std::make_unique<JClass>();
    c->name = name;
    c->superCls = clsObject;
    c->superName = "java/lang/Object";
    c->isBuiltin = true;
    c->isArray = true;
    c->clinitDone = true;
    c->layoutDone = true;
    c->gapUsed = true;
    c->instSize = sizeof(JHeader);
    std::string elem = name.substr(1);
    if (!elem.empty()) {
      if (elem[0] == '[') {
        c->elemAtype = HK_REF_ARRAY;
        c->elemCls = resolveArrayClass(elem);
      } else if (elem[0] == 'L' && elem.back() == ';') {
        c->elemAtype = HK_REF_ARRAY;
        std::string inner = elem.substr(1, elem.size() - 2);
        c->elemCls = resolveClass(inner);
        if (!c->elemCls)
          c->elemCls = clsObject;
      } else {
        c->elemAtype = descToAtype(elem[0]);
      }
    }
    JClass* ptr = c.get();
    classMap[name] = ptr;
    classes.push_back(std::move(c));
    return ptr;
  }

  JClass* resolveClass(const std::string& rawName) {
    if (rawName.empty())
      return nullptr;
    if (auto it = classMap.find(rawName); it != classMap.end())
      return it->second;
    if (rawName[0] == '[')
      return resolveArrayClass(rawName);
    std::string entryName = rawName + ".class";
    for (const std::string& cp : classPaths) {
      if (isJarPath(cp)) {
        if (JarArchive* jar = getJar(cp)) {
          std::vector<uint8_t> bytes;
          if (jar->readEntry(entryName, bytes))
            if (JClass* loaded = loadBytes(bytes.data(), bytes.size()))
              return loaded;
        }
      } else {
        std::string full = cp + "/" + entryName;
        if (JClass* loaded = loadFile(full.c_str()))
          return loaded;
      }
    }
    return nullptr;
  }

  // Transitively load all user classes referenced by loaded classes' constant pools.
  void loadTransitive() {
    for (size_t i = 0; i < classes.size(); i++) {
      JClass* c = classes[i].get();
      if (c->isBuiltin)
        continue;
      std::vector<std::string> refs;
      for (const CpEntry& e : c->cp) {
        if (e.tag == CP_Class) {
          std::string nm = c->utf8((uint16_t)e.u1);
          if (!nm.empty())
            refs.push_back(nm);
        }
      }
      for (const std::string& nm : refs)
        resolveClass(nm);
    }
  }

  JClass* findClass(const std::string& n) { return resolveClass(n); }

  JMethod* findOwnMethod(JClass* c, const std::string& n, const std::string& d) {
    if (c)
      for (auto& m : c->methods)
        if (m.name == n && (d.empty() || m.desc == d))
          return &m;
    return nullptr;
  }

  JMethod* findMethod(JClass* c, const std::string& n, const std::string& d) {
    for (JClass* cur = c; cur; cur = cur->superCls)
      if (JMethod* m = findOwnMethod(cur, n, d))
        return m;
    return nullptr;
  }

  JMethod* findIfaceDefaultMethod(JClass* c, const std::string& n, const std::string& d) {
    if (!c)
      return nullptr;
    for (JClass* ic : c->interfaces) {
      if (JMethod* m = findOwnMethod(ic, n, d); m && !m->isAbstract && !m->code.empty())
        return m;
      if (JMethod* m = findIfaceDefaultMethod(ic, n, d))
        return m;
    }
    return c->superCls ? findIfaceDefaultMethod(c->superCls, n, d) : nullptr;
  }

  JMethod* findVirtualMethod(JClass* dynCls, const std::string& n, const std::string& d) {
    if (!dynCls)
      return nullptr;
    for (const VTableEntry& ve : dynCls->vtable)
      if (ve.name == n && ve.desc == d && ve.method && !ve.method->isAbstract)
        return ve.method;
    if (JMethod* m = findMethod(dynCls, n, d); m && !m->isAbstract)
      return m;
    return findIfaceDefaultMethod(dynCls, n, d);
  }

  JField* findField(JClass* c, const std::string& n, JClass** ownerOut = nullptr) {
    for (JClass* cur = c; cur; cur = cur->superCls) {
      for (auto& f : cur->fields)
        if (f.name == n) {
          if (ownerOut)
            *ownerOut = cur;
          return &f;
        }
      for (JClass* ic : cur->interfaces)
        if (JField* f = findField(ic, n, ownerOut))
          return f;
    }
    return nullptr;
  }

  bool isAssignableFrom(JClass* target, JClass* src) const {
    if (!target || !src)
      return false;
    if (target == src || target == clsObject)
      return true;
    if (target->isArray && src->isArray) {
      if (target->elemAtype != src->elemAtype)
        return false;
      if (target->elemAtype != HK_REF_ARRAY)
        return true;
      return isAssignableFrom(target->elemCls, src->elemCls);
    }
    for (JClass* cur = src; cur; cur = cur->superCls) {
      if (cur == target)
        return true;
      for (JClass* ic : cur->interfaces)
        if (isAssignableFrom(target, ic))
          return true;
    }
    return false;
  }

  // Synthesize or return cached JLambdaInfo for a LambdaMetafactory invokedynamic site.
  JLambdaInfo* getOrCreateLambdaInfo(JClass& cls, uint16_t cpIdx) {
    uint64_t key = ((uint64_t)(uintptr_t)&cls << 16) ^ (uint64_t)cpIdx;
    if (auto it = lambdaSiteMap.find(key); it != lambdaSiteMap.end())
      return it->second;
    if (cpIdx >= cls.cp.size() || cls.cp[cpIdx].tag != CP_InvokeDynamic)
      return nullptr;
    const CpEntry& indy = cls.cp[cpIdx];
    if (indy.u1 >= cls.bootstrapMethods.size())
      return nullptr;
    const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
    std::string bCls, bNm, bDesc;
    if (bm.methodHandleIdx < cls.cp.size() && cls.cp[bm.methodHandleIdx].tag == CP_MethodHandle)
      cls.memberRef((uint16_t)cls.cp[bm.methodHandleIdx].u2, bCls, bNm, bDesc);
    if (bCls != "java/lang/invoke/LambdaMetafactory" || bm.args.size() < 3)
      return nullptr;

    auto info = std::make_unique<JLambdaInfo>();
    std::string indyDesc;
    cls.nameAndType((uint16_t)indy.u2, info->samName, indyDesc);
    JType indyRet = JT_VOID;
    parseMethodDesc(indyDesc, info->capTypes, indyRet, &info->capRaw);
    size_t rp = indyDesc.find(')');
    std::string ifaceName = "java/lang/Object";
    if (rp != std::string::npos && rp + 2 < indyDesc.size() && indyDesc[rp + 1] == 'L') {
      size_t semi = indyDesc.find(';', rp + 2);
      if (semi != std::string::npos)
        ifaceName = indyDesc.substr(rp + 2, semi - (rp + 2));
    }
    info->ifaceCls = resolveClass(ifaceName);
    if (!info->ifaceCls)
      info->ifaceCls = addBuiltin(ifaceName, clsObject, true);

    if (bm.args[0] < cls.cp.size() && cls.cp[bm.args[0]].tag == CP_MethodType)
      info->samDesc = cls.utf8((uint16_t)cls.cp[bm.args[0]].u1);
    if (bm.args[2] < cls.cp.size() && cls.cp[bm.args[2]].tag == CP_MethodType)
      info->instDesc = cls.utf8((uint16_t)cls.cp[bm.args[2]].u1);
    parseMethodDesc(info->samDesc, info->samParams, info->samRet, &info->samRaw);
    parseMethodDesc(info->instDesc, info->instParams, info->instRet, &info->instRaw);
    size_t sp = info->samDesc.find(')');
    if (sp != std::string::npos && sp + 1 < info->samDesc.size())
      info->samRetRaw = info->samDesc[sp + 1];
    size_t ip = info->instDesc.find(')');
    if (ip != std::string::npos && ip + 1 < info->instDesc.size())
      info->instRetRaw = info->instDesc[ip + 1];

    if (bm.args[1] < cls.cp.size() && cls.cp[bm.args[1]].tag == CP_MethodHandle) {
      info->implKind = (uint8_t)cls.cp[bm.args[1]].u1;
      cls.memberRef((uint16_t)cls.cp[bm.args[1]].u2, info->implClsName, info->implMethodName, info->implMethodDesc);
      parseMethodDesc(info->implMethodDesc, info->implParams, info->implRet, &info->implRaw);
      info->implCls = resolveClass(info->implClsName);
      if (info->implCls)
        info->implMethod = findMethod(info->implCls, info->implMethodName, info->implMethodDesc);
    }

    // Create a unique concrete synthetic class implementing ifaceCls for CHA/PIC dispatch.
    std::string synthName = cls.name + "$$Lambda$" + std::to_string(lambdas.size());
    JClass* sc = addBuiltin(synthName, clsObject, false);
    sc->isBuiltin = false;  // participates in CHA/PIC
    sc->interfaces.push_back(info->ifaceCls);
    info->ifaceCls->subclasses.push_back(sc);
    sc->lambdaInfo = info.get();
    info->synthCls = sc;

    // Check if direct RIR devirtualization & inlining is possible (no boxing/unboxing needed).
    if (info->implMethod && (info->implKind == 5 || info->implKind == 6 || info->implKind == 7)) {
      size_t expectArgs = info->implMethod->params.size() + (info->implMethod->isStatic ? 0 : 1);
      if (info->capTypes.size() + info->samParams.size() == expectArgs && info->samRet == info->implMethod->ret) {
        bool match = true;
        size_t pos = 0;
        auto checkTy = [&](JType have) {
          JType want = (!info->implMethod->isStatic && pos == 0)
                           ? JT_REF
                           : info->implMethod->params[pos - (info->implMethod->isStatic ? 0 : 1)];
          if (have != want)
            match = false;
          pos++;
        };
        for (JType t : info->capTypes)
          checkTy(t);
        for (JType t : info->samParams)
          checkTy(t);
        info->directJitOk = match;
      }
    }

    JLambdaInfo* ptr = info.get();
    lambdas.push_back(std::move(info));
    lambdaSiteMap[key] = ptr;
    return ptr;
  }

  JRecordBsmInfo* getOrCreateRecordBsmInfo(JClass& cls, uint16_t cpIdx) {
    uint64_t key = ((uint64_t)(uintptr_t)&cls << 16) ^ (uint64_t)cpIdx;
    if (auto it = recordBsmMap.find(key); it != recordBsmMap.end())
      return it->second;
    if (cpIdx >= cls.cp.size() || cls.cp[cpIdx].tag != CP_InvokeDynamic)
      return nullptr;
    const CpEntry& indy = cls.cp[cpIdx];
    if (indy.u1 >= cls.bootstrapMethods.size())
      return nullptr;
    const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
    if (bm.args.size() < 2)
      return nullptr;
    auto info = std::make_unique<JRecordBsmInfo>();
    std::string indyDesc;
    cls.nameAndType((uint16_t)indy.u2, info->opName, indyDesc);
    if (bm.args[0] < cls.cp.size() && cls.cp[bm.args[0]].tag == CP_Class)
      info->recordCls = resolveClass(cls.className(bm.args[0]));
    if (!info->recordCls)
      info->recordCls = &cls;
    std::string namesStr;
    if (bm.args[1] < cls.cp.size() && cls.cp[bm.args[1]].tag == CP_String)
      namesStr = cls.utf8((uint16_t)cls.cp[bm.args[1]].u1);
    if (!namesStr.empty()) {
      size_t pos = 0;
      while (pos <= namesStr.size()) {
        size_t semi = namesStr.find(';', pos);
        info->names.push_back(semi == std::string::npos ? namesStr.substr(pos) : namesStr.substr(pos, semi - pos));
        if (semi == std::string::npos)
          break;
        pos = semi + 1;
      }
    }
    for (size_t i = 2; i < bm.args.size(); i++) {
      JRecordGetter g;
      if (bm.args[i] < cls.cp.size() && cls.cp[bm.args[i]].tag == CP_MethodHandle) {
        g.kind = (uint8_t)cls.cp[bm.args[i]].u1;
        std::string mc, mn, md;
        cls.memberRef((uint16_t)cls.cp[bm.args[i]].u2, mc, mn, md);
        JClass* targetC = resolveClass(mc);
        if (!targetC)
          targetC = info->recordCls;
        if (g.kind == 1) {
          g.field = findField(targetC, mn);
          g.rawTy = !md.empty() ? md[0] : 'L';
        } else {
          g.method = findMethod(targetC, mn, md);
          size_t rp = md.find(')');
          g.rawTy = (rp != std::string::npos && rp + 1 < md.size()) ? md[rp + 1] : 'L';
        }
      }
      info->getters.push_back(g);
    }
    JRecordBsmInfo* ptr = info.get();
    recordBsms.push_back(std::move(info));
    recordBsmMap[key] = ptr;
    return ptr;
  }

  JSwitchBsmInfo* getOrCreateSwitchBsmInfo(JClass& cls, uint16_t cpIdx, bool isEnum) {
    uint64_t key = ((uint64_t)(uintptr_t)&cls << 16) ^ (uint64_t)cpIdx;
    if (auto it = switchBsmMap.find(key); it != switchBsmMap.end())
      return it->second;
    if (cpIdx >= cls.cp.size() || cls.cp[cpIdx].tag != CP_InvokeDynamic)
      return nullptr;
    const CpEntry& indy = cls.cp[cpIdx];
    if (indy.u1 >= cls.bootstrapMethods.size())
      return nullptr;
    const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
    auto info = std::make_unique<JSwitchBsmInfo>();
    info->isEnumSwitch = isEnum;
    for (uint16_t aidx : bm.args) {
      if (aidx >= cls.cp.size())
        continue;
      const CpEntry& ce = cls.cp[aidx];
      JSwitchLabel lbl;
      if (ce.tag == CP_Class) {
        lbl.kind = 0;
        lbl.cls = resolveClass(cls.utf8((uint16_t)ce.u1));
      } else if (ce.tag == CP_String) {
        lbl.kind = 1;
        lbl.str = cls.utf8((uint16_t)ce.u1);
      } else if (ce.tag == CP_Integer) {
        lbl.kind = 2;
        lbl.iVal = (int32_t)ce.i64;
      } else
        continue;
      info->labels.push_back(std::move(lbl));
    }
    JSwitchBsmInfo* ptr = info.get();
    switchBsms.push_back(std::move(info));
    switchBsmMap[key] = ptr;
    return ptr;
  }

  // Class Hierarchy Analysis: gather all concrete loaded subclasses of `target`
  // and the concrete JMethod* (or lambda target) each dispatches to for (name, desc).
  struct ChaTarget {
    JClass* cls;
    JMethod* method;
    JLambdaInfo* lambda = nullptr;
  };
  void collectChaTargets(JClass* target, const std::string& name, const std::string& desc, std::vector<ChaTarget>& out) {
    out.clear();
    if (!target)
      return;
    for (auto& up : classes) {
      JClass* c = up.get();
      if (c->isAbstract || c->isInterface)
        continue;
      if (c->lambdaInfo) {
        if (isAssignableFrom(target, c) && c->lambdaInfo->samName == name && c->lambdaInfo->samDesc == desc)
          out.push_back({c, c->lambdaInfo->implMethod, c->lambdaInfo});
        continue;
      }
      if (c->isBuiltin)
        continue;
      if (!isAssignableFrom(target, c))
        continue;
      if (JMethod* m = findVirtualMethod(c, name, desc))
        out.push_back({c, m, nullptr});
    }
  }

  bool hasConcreteSubclass(JClass* c) const {
    if (!c)
      return false;
    for (JClass* sub : c->subclasses) {
      if (!sub->isAbstract && !sub->isInterface)
        return true;
      if (hasConcreteSubclass(sub))
        return true;
    }
    return false;
  }

  bool needsClinit(JClass* c) const {
    for (JClass* cur = c; cur; cur = cur->superCls)
      if (cur->hasClinit && !cur->clinitDone)
        return true;
    return false;
  }
};

// --- GC Collect Implementation ---

__attribute__((noinline)) void GcHeap::collect() {
  syncFastBumps();
  gcRuns++;
  bytesSinceGc = 0;

  // Flush callee-saved registers onto C stack.
  jmp_buf regs;
  setjmp(regs);
  volatile uintptr_t sp = (uintptr_t)&regs;

  std::vector<JHeader*> wl;
  wl.reserve(4096);

  // 1. Conservative C stack scan.
  uintptr_t spVal = sp;
  uintptr_t lo = std::min<uintptr_t>(spVal, gStackBottom);
  uintptr_t hi = std::max<uintptr_t>(spVal, gStackBottom);
  lo &= ~(uintptr_t)(sizeof(uintptr_t) - 1);
  for (uintptr_t p = lo; p + sizeof(uintptr_t) <= hi; p += sizeof(uintptr_t)) {
    uintptr_t word = 0;
    memcpy(&word, (const void*)p, sizeof(word));
    markAddr(word, wl);
  }

  // 2. Exact roots: interpreter frames, globals, caches, statics, interned strings, Class objects.
  for (InterpFrame* f = gInterpTop; f; f = f->prev) {
    for (const JVal& v : *f->loc)
      if (v.ty == JT_REF)
        markAddr((uintptr_t)v.p(), wl);
    for (const JVal& v : *f->stk)
      if (v.ty == JT_REF)
        markAddr((uintptr_t)v.p(), wl);
  }
  markExact(gPendingExc, wl);
  markExact(gSystemOut, wl);
  markExact(gSystemErr, wl);
  markExact(gSystemIn, wl);
  markExact(gCurThread, wl);
  for (JHeader* th : gThreadRoots)
    markExact(th, wl);
  for (JHeader* h : gIntCache)
    markExact(h, wl);
  for (JHeader* h : gBoolCache)
    markExact(h, wl);
  for (auto& kv : internedStrings)
    markExact(kv.second, wl);
  if (gRt) {
    for (auto& cp : gRt->classes) {
      JClass* c = cp.get();
      markExact(c->classObj, wl);
      for (size_t i = 0; i < c->statics.size(); i++)
        if (i < c->staticTypes.size() && c->staticTypes[i] == JT_REF)
          markAddr((uintptr_t)c->statics[i], wl);
    }
  }

  // 3. Exact heap tracing.
  while (!wl.empty()) {
    JHeader* h = wl.back();
    wl.pop_back();
    uint32_t k = heapKind(h);
    if (k == HK_OBJ) {
      if (JClass* c = h->cls) {
        uint8_t* base = (uint8_t*)h;
        for (uint32_t off : c->refFieldOffsets) {
          JHeader* child = nullptr;
          memcpy(&child, base + off, sizeof(child));
          markExact(child, wl);
        }
      }
    } else if (k == HK_REF_ARRAY) {
      JHeader** elems = (JHeader**)(h + 1);
      for (int32_t i = 0; i < h->len; i++)
        markExact(elems[i], wl);
    } else if (k == HK_STRBUF) {
      JStrBufBody* sb = (JStrBufBody*)(h + 1);
      markExact(sb->buf, wl);
    } else if (k == HK_STRING_BOX) {
      JHeader* inner = nullptr;
      memcpy(&inner, h + 1, sizeof(inner));
      markExact(inner, wl);
    } else if (k == HK_LAMBDA) {
      JLambdaBody* lb = (JLambdaBody*)(h + 1);
      if (lb->info) {
        uint64_t* caps = (uint64_t*)(lb + 1);
        for (size_t i = 0; i < lb->info->capTypes.size(); i++)
          if (lb->info->capTypes[i] == JT_REF)
            markAddr((uintptr_t)caps[i], wl);
      }
    }
  }

  // Sweep cached regex programs whose owning Pattern was not marked.
  size_t rxW = 0;
  for (size_t i = 0; i < rxProgs.size(); i++)
    if (isMarked(rxProgs[i].first))
      rxProgs[rxW++] = rxProgs[i];
    else
      deleteRxProg(rxProgs[i].second);
  rxProgs.resize(rxW);

  // Sweep registered native handles whose owning Java object was not marked.
  size_t nhW = 0;
  for (size_t i = 0; i < nativeHandles.size(); i++)
    if (isMarked(nativeHandles[i].owner))
      nativeHandles[nhW++] = nativeHandles[i];
    else if (nativeHandles[i].dtor && nativeHandles[i].ptr)
      nativeHandles[i].dtor(nativeHandles[i].ptr);
  nativeHandles.resize(nhW);

  // 4. Sweep small slabs and rebuild size-class free lists & fast bumps.
  size_t liveBytes = 0;
  for (auto& c : classes) {
    c.freeHead = nullptr;
    c.activeSlab = nullptr;
  }
  for (auto& fb : fastBump) {
    fb.ptr = nullptr;
    fb.end = nullptr;
  }
  emptySlabs.clear();

  size_t maxCachedEmpty = std::max<size_t>(512, gcThreshold / kSlabSize + 64);
  std::vector<SlabHeader*> keptSlabs;
  keptSlabs.reserve(slabs.size());
  for (SlabHeader* sh : slabs) {
    if (!sh->slotSize) {
      if (emptySlabs.size() < maxCachedEmpty) {
        emptySlabs.push_back(sh);
        keptSlabs.push_back(sh);
      } else
        free(sh);
      continue;
    }
    uint32_t nWords = (sh->bump + 63u) >> 6;
    uint32_t liveSlots = 0;
    for (uint32_t w = 0; w < nWords; w++) {
      sh->allocBits[w] &= sh->markBits[w];
      sh->markBits[w] = 0;
      liveSlots += (uint32_t)__builtin_popcountll(sh->allocBits[w]);
    }
    if (liveSlots == 0) {
      sh->slotSize = 0;
      sh->bump = 0;
      if (emptySlabs.size() < maxCachedEmpty) {
        emptySlabs.push_back(sh);
        keptSlabs.push_back(sh);
      } else
        free(sh);
      continue;
    }
    keptSlabs.push_back(sh);
    liveBytes += (size_t)liveSlots * sh->slotSize;
    SizeClass& sc = classes[sh->sizeClass];
    if (!sc.activeSlab && sh->bump < sh->capacity)
      installBumpSlab(sh->sizeClass, sh);
    uint8_t* dataBase = (uint8_t*)sh + kSlabDataOff;
    for (uint32_t w = 0; w < nWords; w++) {
      uint64_t freeMask = ~sh->allocBits[w];
      uint32_t baseIdx = w << 6;
      if (baseIdx + 64 > sh->bump) {
        uint32_t rem = sh->bump - baseIdx;
        freeMask &= rem >= 64 ? ~0ULL : ((1ULL << rem) - 1ULL);
      }
      while (freeMask) {
        uint32_t bit = (uint32_t)__builtin_ctzll(freeMask);
        freeMask &= freeMask - 1;
        uint32_t idx = baseIdx + bit;
        FreeNode* fn = (FreeNode*)(dataBase + (size_t)idx * sh->slotSize);
        fn->next = sc.freeHead;
        fn->slotIdx = idx;
        sc.freeHead = fn;
      }
    }
  }
  slabs.swap(keptSlabs);

  // 5. Sweep large objects.
  size_t writeIdx = 0;
  for (size_t i = 0; i < largeObjs.size(); i++)
    if (largeObjs[i].ptr->kind & kMarkFlag) {
      largeObjs[i].ptr->kind &= ~kMarkFlag;
      liveBytes += largeObjs[i].bytes;
      largeObjs[writeIdx++] = largeObjs[i];
    } else
      free(largeObjs[i].ptr);
  largeObjs.resize(writeIdx);

  gcThreshold = std::max<size_t>(32 * 1024 * 1024, liveBytes * 3);
}

// --- Allocation & Runtime Object Helpers ---

static JHeader* jvmNewObjRaw(JClass* cls) {
  JHeader* h = (JHeader*)gHeap.allocRaw(cls->instSize, HK_OBJ);
  h->len = 0;
  h->cls = cls;
  return h;
}
static void* jvmNewObj(void* clsPtr) { return jvmNewObjRaw((JClass*)clsPtr); }

static void* jvmNewArray(int32_t atype, int32_t len) {
  if (len < 0)
    jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(len));
  size_t total = sizeof(JHeader) + (size_t)len * atypeSize((uint8_t)atype);
  JHeader* h = (JHeader*)gHeap.allocRaw(total, (uint32_t)atype);
  h->len = len;
  if (gRt)
    h->cls = ((uint32_t)atype < countof(gRt->primArrCls) && gRt->primArrCls[atype])
                 ? gRt->primArrCls[atype]
                 : gRt->resolveArrayClass(atypeArrayName((uint8_t)atype));
  return h;
}

static void* jvmNewRefArray(void* arrClsPtr, int32_t len) {
  if (len < 0)
    jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(len));
  size_t total = sizeof(JHeader) + (size_t)len * sizeof(void*);
  JHeader* h = (JHeader*)gHeap.allocRaw(total, HK_REF_ARRAY);
  h->len = len;
  h->cls = (JClass*)arrClsPtr;
  return h;
}

static JHeader* jvmNewMultiArrayRec(JClass* arrCls, const int32_t* dims, int32_t ndims) {
  int32_t len = dims[0];
  if (ndims == 1) {
    if (arrCls->elemAtype != HK_REF_ARRAY)
      return (JHeader*)jvmNewArray((int32_t)arrCls->elemAtype, len);
    return (JHeader*)jvmNewRefArray(arrCls, len);
  }
  JHeader* arr = (JHeader*)jvmNewRefArray(arrCls, len);
  JHeader** elems = (JHeader**)(arr + 1);
  for (int32_t i = 0; i < len; i++)
    elems[i] = jvmNewMultiArrayRec(arrCls->elemCls, dims + 1, ndims - 1);
  return arr;
}

static void* jvmMultiNewArray(void* arrClsPtr, const int32_t* dims, int32_t ndims) {
  for (int32_t i = 0; i < ndims; i++)
    if (dims[i] < 0)
      jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(dims[i]));
  return jvmNewMultiArrayRec((JClass*)arrClsPtr, dims, ndims);
}

static JHeader* jvmNewString(const char* s, size_t len) {
  JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + len + 1, HK_STRING);
  h->len = (int32_t)len;
  h->cls = gRt ? gRt->clsString : nullptr;
  if (len)
    memcpy(h + 1, s, len);
  ((char*)(h + 1))[len] = '\0';
  return h;
}

static JHeader* jvmInternString(const std::string& s) {
  bool mt = gMultiThreaded.load(std::memory_order_acquire);
  if (mt)
    pthread_mutex_lock(&gRtMutex);
  auto it = gHeap.internedStrings.find(s);
  if (it != gHeap.internedStrings.end()) {
    JHeader* res = it->second;
    if (mt)
      pthread_mutex_unlock(&gRtMutex);
    return res;
  }
  JHeader* h = jvmNewString(s.data(), s.size());
  gHeap.internedStrings.emplace(s, h);
  if (mt)
    pthread_mutex_unlock(&gRtMutex);
  return h;
}

static JHeader* jvmClassObj(JClass* cls) {
  if (!cls)
    return nullptr;
  if (!cls->classObj) {
    bool mt = gMultiThreaded.load(std::memory_order_acquire);
    if (mt)
      pthread_mutex_lock(&gRtMutex);
    if (!cls->classObj) {
      JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + sizeof(JClassObjBody));
      h->kind = HK_CLASS;
      h->cls = gRt ? gRt->clsClass : nullptr;
      ((JClassObjBody*)(h + 1))->target = cls;
      cls->classObj = h;
    }
    if (mt)
      pthread_mutex_unlock(&gRtMutex);
  }
  return cls->classObj;
}

template <typename T, typename Arg>
static JHeader* jvmBoxPrim(JClass* cls, Arg v) {
  JHeader* h = jvmNewObjRaw(cls);
  T tv = (T)v;
  memcpy((uint8_t*)h + cls->fields[0].offset, &tv, sizeof(T));
  return h;
}
template <typename T, typename Ret = T>
static Ret jvmUnboxPrim(JClass* cls, void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  T v{};
  memcpy(&v, (uint8_t*)p + cls->fields[0].offset, sizeof(T));
  return (Ret)v;
}

static void* jvmBoxInt(int32_t v) {
  if (v >= -128 && v <= 127) {
    JHeader*& slot = gIntCache[v + 128];
    if (!slot)
      slot = jvmBoxPrim<int32_t>(gRt->clsInteger, v);
    return slot;
  }
  return jvmBoxPrim<int32_t>(gRt->clsInteger, v);
}
static void* jvmBoxLong(int64_t v) { return jvmBoxPrim<int64_t>(gRt->clsLong, v); }
static void* jvmBoxDouble(double v) { return jvmBoxPrim<double>(gRt->clsDouble, v); }
static void* jvmBoxFloat(float v) { return jvmBoxPrim<float>(gRt->clsFloat, v); }
static void* jvmBoxBool(int32_t v) {
  int idx = v ? 1 : 0;
  JHeader*& slot = gBoolCache[idx];
  if (!slot)
    slot = jvmBoxPrim<uint8_t>(gRt->clsBoolean, idx);
  return slot;
}
static void* jvmBoxChar(int32_t v) { return jvmBoxPrim<uint16_t>(gRt->clsCharacter, v); }
static void* jvmBoxByte(int32_t v) { return jvmBoxPrim<int8_t>(gRt->clsByte, v); }
static void* jvmBoxShort(int32_t v) { return jvmBoxPrim<int16_t>(gRt->clsShort, v); }

static int32_t jvmUnboxInt(void* p) { return jvmUnboxPrim<int32_t>(gRt->clsInteger, p); }
static int64_t jvmUnboxLong(void* p) { return jvmUnboxPrim<int64_t>(gRt->clsLong, p); }
static double jvmUnboxDouble(void* p) { return jvmUnboxPrim<double>(gRt->clsDouble, p); }
static float jvmUnboxFloat(void* p) { return jvmUnboxPrim<float>(gRt->clsFloat, p); }
static int32_t jvmUnboxBool(void* p) { return jvmUnboxPrim<uint8_t, int32_t>(gRt->clsBoolean, p) ? 1 : 0; }
static int32_t jvmUnboxChar(void* p) { return jvmUnboxPrim<uint16_t, int32_t>(gRt->clsCharacter, p); }
static int32_t jvmUnboxByte(void* p) { return jvmUnboxPrim<int8_t, int32_t>(gRt->clsByte, p); }
static int32_t jvmUnboxShort(void* p) { return jvmUnboxPrim<int16_t, int32_t>(gRt->clsShort, p); }

// --- Monitors, Synchronization & wait/notify ---

static JMonitor* getMonitor(void* obj) {
  pthread_mutex_lock(&gMonitorTableMtx);
  auto& slot = gMonitorTable[obj];
  if (!slot)
    slot = std::make_unique<JMonitor>();
  JMonitor* mon = slot.get();
  pthread_mutex_unlock(&gMonitorTableMtx);
  return mon;
}

static void jvmMonitorEnter(void* obj) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMonitor* mon = getMonitor(obj);
  pthread_t self = pthread_self();
  pthread_mutex_lock(&mon->mtx);
  while (mon->count > 0 && !pthread_equal(mon->owner, self))
    pthread_cond_wait(&mon->lockCv, &mon->mtx);
  mon->owner = self;
  mon->count++;
  pthread_mutex_unlock(&mon->mtx);
}

static void jvmMonitorExit(void* obj) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMonitor* mon = getMonitor(obj);
  pthread_t self = pthread_self();
  pthread_mutex_lock(&mon->mtx);
  if (mon->count <= 0 || !pthread_equal(mon->owner, self)) {
    pthread_mutex_unlock(&mon->mtx);
    jvmThrowNew("java/lang/IllegalMonitorStateException", "");
  }
  mon->count--;
  if (mon->count == 0)
    pthread_cond_signal(&mon->lockCv);
  pthread_mutex_unlock(&mon->mtx);
}

static void jvmSyncEnter(void* obj) {
  jvmMonitorEnter(obj);
  gSyncStack.push_back(obj);
}

static void jvmSyncExit(void* obj) {
  if (!gSyncStack.empty() && gSyncStack.back() == obj)
    gSyncStack.pop_back();
  jvmMonitorExit(obj);
}

static void jvmObjWait(void* obj, int64_t timeoutMs) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (timeoutMs < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "timeout value is negative");
  JMonitor* mon = getMonitor(obj);
  pthread_t self = pthread_self();
  pthread_mutex_lock(&mon->mtx);
  if (mon->count <= 0 || !pthread_equal(mon->owner, self)) {
    pthread_mutex_unlock(&mon->mtx);
    jvmThrowNew("java/lang/IllegalMonitorStateException", "");
  }
  int32_t savedCount = mon->count;
  mon->count = 0;
  pthread_cond_signal(&mon->lockCv);
  if (timeoutMs == 0) {
    pthread_cond_wait(&mon->waitCv, &mon->mtx);
  } else {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeoutMs / 1000;
    ts.tv_nsec += (timeoutMs % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
      ts.tv_sec++;
      ts.tv_nsec -= 1000000000L;
    }
    pthread_cond_timedwait(&mon->waitCv, &mon->mtx, &ts);
  }
  while (mon->count > 0 && !pthread_equal(mon->owner, self))
    pthread_cond_wait(&mon->lockCv, &mon->mtx);
  mon->owner = self;
  mon->count = savedCount;
  pthread_mutex_unlock(&mon->mtx);
}

static void jvmObjNotify(void* obj, bool all) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMonitor* mon = getMonitor(obj);
  pthread_t self = pthread_self();
  pthread_mutex_lock(&mon->mtx);
  if (mon->count <= 0 || !pthread_equal(mon->owner, self)) {
    pthread_mutex_unlock(&mon->mtx);
    jvmThrowNew("java/lang/IllegalMonitorStateException", "");
  }
  if (all)
    pthread_cond_broadcast(&mon->waitCv);
  else
    pthread_cond_signal(&mon->waitCv);
  pthread_mutex_unlock(&mon->mtx);
}

// --- StackTraceElement & Exception Throwing ---

struct JStackTraceElemFields {
  JHeader* className;
  JHeader* methodName;
  JHeader* fileName;
  int32_t lineNumber;
};

static std::string dottedClassName(const std::string& internal) {
  std::string s = internal;
  for (char& ch : s)
    if (ch == '/')
      ch = '.';
  return s;
}

static JHeader* makeStackTraceElem(JClass* cls, JMethod* method, size_t pc) {
  JHeader* e = jvmNewObjRaw(gRt->clsStackTraceElement);
  JStackTraceElemFields* f = (JStackTraceElemFields*)(e + 1);
  std::string cn = cls ? dottedClassName(cls->name) : "";
  f->className = jvmNewString(cn.data(), cn.size());
  std::string mn = method ? method->name : "";
  f->methodName = jvmNewString(mn.data(), mn.size());
  if (cls && !cls->sourceFile.empty())
    f->fileName = jvmNewString(cls->sourceFile.data(), cls->sourceFile.size());
  else
    f->fileName = nullptr;
  f->lineNumber = method ? method->lineForPc(pc) : -1;
  return e;
}

static std::string formatStackTraceElem(void* elem) {
  if (!elem)
    return "null";
  JStackTraceElemFields* f = (JStackTraceElemFields*)((JHeader*)elem + 1);
  std::string s;
  if (f->className && heapKind(f->className) == HK_STRING)
    s.append(jstrData(f->className), (size_t)f->className->len);
  s.push_back('.');
  if (f->methodName && heapKind(f->methodName) == HK_STRING)
    s.append(jstrData(f->methodName), (size_t)f->methodName->len);
  s.push_back('(');
  if (f->fileName && heapKind(f->fileName) == HK_STRING && f->fileName->len > 0) {
    s.append(jstrData(f->fileName), (size_t)f->fileName->len);
    if (f->lineNumber >= 0) {
      s.push_back(':');
      s += std::to_string(f->lineNumber);
    }
  } else {
    s += "Unknown Source";
  }
  s.push_back(')');
  return s;
}

static void jvmFillInStackTrace(JHeader* exc, JClass* jitCls = nullptr, JMethod* jitMethod = nullptr, size_t jitPc = 0) {
  if (!exc || !gRt || !gRt->clsThrowable || !gRt->isAssignableFrom(gRt->clsThrowable, exc->cls))
    return;
  std::vector<JHeader*> frames;
  if (jitCls && jitMethod)
    frames.push_back(makeStackTraceElem(jitCls, jitMethod, jitPc));
  for (InterpFrame* f = gInterpTop; f; f = f->prev) {
    if (f->cls && f->method) {
      size_t fpc = f->pcPtr ? *f->pcPtr : 0;
      if (frames.size() == 1 && jitCls == f->cls && jitMethod == f->method)
        continue;
      frames.push_back(makeStackTraceElem(f->cls, f->method, fpc));
    }
  }
  JClass* arrCls = gRt->resolveArrayClass("[Ljava/lang/StackTraceElement;");
  JHeader* arr = (JHeader*)jvmNewRefArray(arrCls, (int32_t)frames.size());
  JHeader** el = (JHeader**)(arr + 1);
  for (size_t i = 0; i < frames.size(); i++)
    el[i] = frames[i];
  memcpy((uint8_t*)exc + gRt->clsThrowable->fields[1].offset, &arr, sizeof(arr));
}

static JHeader* jvmThrowableGetStackTrace(void* exc) {
  if (!exc)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* arr = nullptr;
  memcpy(&arr, (uint8_t*)exc + gRt->clsThrowable->fields[1].offset, sizeof(arr));
  if (!arr) {
    JClass* arrCls = gRt->resolveArrayClass("[Ljava/lang/StackTraceElement;");
    arr = (JHeader*)jvmNewRefArray(arrCls, 0);
  }
  return arr;
}

static JHeader* jvmThrowableGetSuppressed(void* exc) {
  if (!exc)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* arr = nullptr;
  memcpy(&arr, (uint8_t*)exc + gRt->clsThrowable->fields[3].offset, sizeof(arr));
  if (!arr)
    arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Throwable;"), 0);
  return arr;
}

static void jvmThrowableAddSuppressed(void* exc, void* sup) {
  if (!exc || !sup)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (exc == sup)
    jvmThrowNew("java/lang/IllegalArgumentException", "Self-suppression not permitted");
  JHeader* old = nullptr;
  memcpy(&old, (uint8_t*)exc + gRt->clsThrowable->fields[3].offset, sizeof(old));
  int32_t oldLen = old ? old->len : 0;
  JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Throwable;"), oldLen + 1);
  JHeader** dst = (JHeader**)(arr + 1);
  if (oldLen > 0)
    memcpy(dst, old + 1, (size_t)oldLen * sizeof(JHeader*));
  dst[oldLen] = (JHeader*)sup;
  memcpy((uint8_t*)exc + gRt->clsThrowable->fields[3].offset, &arr, sizeof(arr));
}

static void jvmThrowablePrintStackTrace(void* exc, FILE* fp = stderr) {
  if (!exc)
    return;
  JHeader* h = (JHeader*)exc;
  std::string cname = h->cls ? dottedClassName(h->cls->name) : "java.lang.Throwable";
  JHeader* msg = nullptr;
  if (gRt && gRt->clsThrowable && h->cls && gRt->isAssignableFrom(gRt->clsThrowable, h->cls))
    memcpy(&msg, (uint8_t*)h + gRt->clsThrowable->fields[0].offset, sizeof(msg));
  if (msg && isJString(msg) && msg->len > 0)
    fprintf(fp, "%s: %s\n", cname.c_str(), jstrData(msg));
  else
    fprintf(fp, "%s\n", cname.c_str());
  JHeader* st = nullptr;
  if (gRt && gRt->clsThrowable && h->cls && gRt->isAssignableFrom(gRt->clsThrowable, h->cls))
    memcpy(&st, (uint8_t*)h + gRt->clsThrowable->fields[1].offset, sizeof(st));
  if (st && heapKind(st) == HK_REF_ARRAY) {
    JHeader** el = (JHeader**)(st + 1);
    for (int32_t i = 0; i < st->len; i++)
      fprintf(fp, "\tat %s\n", formatStackTraceElem(el[i]).c_str());
  }
  JHeader* sup = nullptr;
  if (gRt && gRt->clsThrowable && h->cls && gRt->isAssignableFrom(gRt->clsThrowable, h->cls))
    memcpy(&sup, (uint8_t*)h + gRt->clsThrowable->fields[3].offset, sizeof(sup));
  if (sup && heapKind(sup) == HK_REF_ARRAY) {
    JHeader** el = (JHeader**)(sup + 1);
    for (int32_t i = 0; i < sup->len; i++) {
      fprintf(fp, "\tSuppressed: ");
      jvmThrowablePrintStackTrace(el[i], fp);
    }
  }
}

static void jvmThrowableInit(void* exc, void* msg, void* cause, void* jitCls, void* jitMethod, int32_t jitPc) {
  if (!exc || !gRt || !gRt->clsThrowable)
    return;
  if (msg)
    memcpy((uint8_t*)exc + gRt->clsThrowable->fields[0].offset, &msg, sizeof(msg));
  if (cause)
    memcpy((uint8_t*)exc + gRt->clsThrowable->fields[2].offset, &cause, sizeof(cause));
  jvmFillInStackTrace((JHeader*)exc, (JClass*)jitCls, (JMethod*)jitMethod, (size_t)jitPc);
}

static JHeader* jvmMakeException(const char* clsName, const std::string& msg,
                                 JClass* jitCls = nullptr, JMethod* jitMethod = nullptr, size_t jitPc = 0) {
  JClass* cls = gRt ? gRt->resolveClass(clsName) : nullptr;
  if (!cls && gRt)
    cls = gRt->clsRuntimeException;
  JHeader* exc = cls ? jvmNewObjRaw(cls) : nullptr;
  if (exc && gRt && gRt->clsThrowable) {
    if (!msg.empty()) {
      JHeader* ms = jvmNewString(msg.data(), msg.size());
      memcpy((uint8_t*)exc + gRt->clsThrowable->fields[0].offset, &ms, sizeof(ms));
    }
    jvmFillInStackTrace(exc, jitCls, jitMethod, jitPc);
  }
  return exc;
}

static JHeader* jvmMakeOob(int32_t kind, int32_t idx, int32_t len,
                           JClass* jitCls = nullptr, JMethod* jitMethod = nullptr, size_t jitPc = 0) {
  if (kind == 0)
    return jvmMakeException("java/lang/NullPointerException", "", jitCls, jitMethod, jitPc);
  if (kind == 1)
    return jvmMakeException("java/lang/ArrayIndexOutOfBoundsException",
                            "Index " + std::to_string(idx) + " out of bounds for length " + std::to_string(len),
                            jitCls, jitMethod, jitPc);
  if (kind == 2)
    return jvmMakeException("java/lang/ArithmeticException", "/ by zero", jitCls, jitMethod, jitPc);
  return jvmMakeException("java/lang/ClassCastException", "", jitCls, jitMethod, jitPc);
}

static void jvmThrowObj(void* excObj) {
  if (!excObj)
    jvmThrowNew("java/lang/NullPointerException", "Cannot throw null exception");
  gPendingExc = (JHeader*)excObj;
  if (gExcTop) {
    while (gSyncStack.size() > gExcTop->savedSyncDepth) {
      void* monObj = gSyncStack.back();
      gSyncStack.pop_back();
      jvmMonitorExit(monObj);
    }
    gInterpTop = gExcTop->savedInterp;
    longjmp(gExcTop->jb, 1);
  }
  fprintf(stderr, "Exception in thread \"main\" ");
  jvmThrowablePrintStackTrace(gPendingExc, stderr);
  exit(1);
}

static void jvmThrowNew(const char* clsName, const std::string& msg) {
  jvmThrowObj(jvmMakeException(clsName, msg));
}

static void jvmThrowOob(int32_t kind, int32_t idx, int32_t len) {
  jvmThrowObj(jvmMakeOob(kind, idx, len));
}

static void* jvmPendExcPtr() { return (void*)&gPendingExc; }

static void jvmSetOob(int32_t kind, int32_t idx, int32_t len, void* jitCls, void* jitMethod, int32_t jitPc) {
  gPendingExc = jvmMakeOob(kind, idx, len, (JClass*)jitCls, (JMethod*)jitMethod, (size_t)jitPc);
}

static void jvmSetThrowObj(void* excObj, void* jitCls, void* jitMethod, int32_t jitPc) {
  if (!excObj)
    gPendingExc = jvmMakeException("java/lang/NullPointerException", "Cannot throw null exception",
                                   (JClass*)jitCls, (JMethod*)jitMethod, (size_t)jitPc);
  else
    gPendingExc = (JHeader*)excObj;
}

// --- Type Checks (checkcast / instanceof) ---

static int32_t jvmInstanceOf(void* obj, void* targetClsPtr) {
  if (!obj || !targetClsPtr || !gRt)
    return 0;
  JHeader* h = (JHeader*)obj;
  return gRt->isAssignableFrom((JClass*)targetClsPtr, h->cls) ? 1 : 0;
}

static void* jvmCheckCast(void* obj, void* targetClsPtr) {
  if (!obj)
    return nullptr;
  if (!jvmInstanceOf(obj, targetClsPtr)) {
    JHeader* h = (JHeader*)obj;
    std::string msg = (h->cls ? h->cls->name : "?") + " cannot be cast to " + ((JClass*)targetClsPtr)->name;
    jvmThrowNew("java/lang/ClassCastException", msg);
  }
  return obj;
}

// --- String / StringBuilder / Formatting / JDK Intrinsics ---

static std::string javaDoubleToString(double v) {
  if (std::isnan(v))
    return "NaN";
  if (std::isinf(v))
    return v < 0 ? "-Infinity" : "Infinity";
  char buf[64];
  if (v == 0.0)
    return std::signbit(v) ? "-0.0" : "0.0";
  snprintf(buf, sizeof(buf), "%.15g", v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos)
    s += ".0";
  return s;
}

static std::string javaFloatToString(float v) {
  if (std::isnan(v))
    return "NaN";
  if (std::isinf(v))
    return v < 0 ? "-Infinity" : "Infinity";
  if (v == 0.0f)
    return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  snprintf(buf, sizeof(buf), "%.7g", (double)v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos)
    s += ".0";
  return s;
}

static std::string jvmAnnoProxyToString(void* obj);
static JClass* descriptorToClass(JvmRuntime& rt, const std::string& desc, size_t& pos);
static std::string objectToStdString(void* obj);
static std::string jvmBigIntToStdString(void* bi, int32_t radix = 10);
static int32_t jvmBigIntCompareTo(void* a, void* b);
static int32_t jvmBigIntHashCode(void* bi);
static std::string jvmBigDecToString(void* p);
static int32_t jvmBigDecCompareTo(void* a, void* b);
static std::string bsToStdString(void* p);
static bool bsEquals(void* a, void* b);
static std::string pathObjStr(void* p);
static std::string instantToStdString(void* obj);
static std::string durationToStdString(void* obj);
static std::string periodToStdString(void* obj);
static std::string fmtIsoDate(int32_t y, int32_t m, int32_t d);
static std::string fmtIsoTime(int32_t hh, int32_t mm, int32_t ss, int32_t ns, bool forceSec);
static int64_t daysFromCivil(int64_t y, int32_t m, int32_t d);

static JHeader* jvmObjectToString(void* obj) {
  std::string s = objectToStdString(obj);
  return jvmNewString(s.data(), s.size());
}

static std::string objectToStdString(void* obj) {
  if (!obj)
    return "null";
  JHeader* h = (JHeader*)obj;
  if (isJString(h))
    return std::string(jstrData(h), (size_t)h->len);
  if (heapKind(h) == HK_STRBUF) {
    JStrBufBody* sb = (JStrBufBody*)(h + 1);
    if (!sb->buf || sb->count <= 0)
      return "";
    return std::string((const char*)(sb->buf + 1), (size_t)sb->count);
  }
  if (gRt && h->cls) {
    if (h->cls == gRt->clsInteger)
      return std::to_string(jvmUnboxInt(h));
    if (h->cls == gRt->clsLong)
      return std::to_string((long long)jvmUnboxLong(h));
    if (h->cls == gRt->clsDouble)
      return javaDoubleToString(jvmUnboxDouble(h));
    if (h->cls == gRt->clsFloat)
      return javaFloatToString(jvmUnboxFloat(h));
    if (h->cls == gRt->clsBoolean)
      return jvmUnboxBool(h) ? "true" : "false";
    if (h->cls == gRt->clsCharacter) {
      char c = (char)jvmUnboxChar(h);
      return std::string(1, c);
    }
    if (h->cls == gRt->clsByte)
      return std::to_string(jvmUnboxByte(h));
    if (h->cls == gRt->clsShort)
      return std::to_string(jvmUnboxShort(h));
    if (h->cls == gRt->clsStackTraceElement)
      return formatStackTraceElem(h);
    if (h->cls == gRt->clsBigInteger)
      return jvmBigIntToStdString(h, 10);
    if (h->cls == gRt->clsBigDecimal)
      return jvmBigDecToString(h);
    if (h->cls == gRt->clsBitSet)
      return bsToStdString(h);
    if (h->cls == gRt->clsPath)
      return pathObjStr(h);
    if (h->cls == gRt->clsInstant)
      return instantToStdString(h);
    if (h->cls == gRt->clsDuration)
      return durationToStdString(h);
    if (h->cls == gRt->clsPeriod)
      return periodToStdString(h);
    if (h->cls == gRt->clsLocalDate) {
      int32_t* f = (int32_t*)(h + 1);
      return fmtIsoDate(f[0], f[1], f[2]);
    }
    if (h->cls == gRt->clsLocalTime) {
      int32_t* f = (int32_t*)(h + 1);
      return fmtIsoTime(f[0], f[1], f[2], f[3], false);
    }
    if (h->cls == gRt->clsLocalDateTime) {
      int32_t* f = (int32_t*)(h + 1);
      return fmtIsoDate(f[0], f[1], f[2]) + "T" + fmtIsoTime(f[3], f[4], f[5], f[6], false);
    }
    if (h->cls == gRt->clsAtomicInteger)
      return std::to_string(__atomic_load_n((int32_t*)(h + 1), __ATOMIC_SEQ_CST));
    if (h->cls == gRt->clsAtomicLong)
      return std::to_string((long long)__atomic_load_n((int64_t*)(h + 1), __ATOMIC_SEQ_CST));
    if (h->cls == gRt->clsAtomicBoolean)
      return __atomic_load_n((int32_t*)(h + 1), __ATOMIC_SEQ_CST) ? "true" : "false";
    if (h->cls == gRt->clsAtomicReference)
      return objectToStdString(__atomic_load_n((void**)(h + 1), __ATOMIC_SEQ_CST));
    if (h->cls == gRt->clsByteOrder || h->cls == gRt->clsCharset) {
      JHeader* nm = nullptr;
      memcpy(&nm, h + 1, sizeof(nm));
      return nm && isJString(nm) ? std::string(jstrData(nm), (size_t)nm->len) : "";
    }
    if (h->cls == gRt->clsMapEntry) {
      void *k = nullptr, *v = nullptr;
      memcpy(&k, h + 1, sizeof(k));
      memcpy(&v, (uint8_t*)(h + 1) + 8, sizeof(v));
      return objectToStdString(k) + "=" + objectToStdString(v);
    }
    if (h->cls == gRt->clsOptionalInt) {
      uint8_t pres = *((uint8_t*)(h + 1) + 4);
      int32_t v = *(int32_t*)(h + 1);
      return pres ? ("OptionalInt[" + std::to_string(v) + "]") : "OptionalInt.empty";
    }
    if (h->cls == gRt->clsOptionalLong) {
      uint8_t pres = *((uint8_t*)(h + 1) + 8);
      int64_t v = *(int64_t*)(h + 1);
      return pres ? ("OptionalLong[" + std::to_string((long long)v) + "]") : "OptionalLong.empty";
    }
    if (h->cls == gRt->clsOptionalDouble) {
      uint8_t pres = *((uint8_t*)(h + 1) + 8);
      double v = *(double*)(h + 1);
      return pres ? ("OptionalDouble[" + javaDoubleToString(v) + "]") : "OptionalDouble.empty";
    }
    if (h->cls == gRt->clsAnnoProxy)
      return jvmAnnoProxyToString(h);
    if (h->cls == gRt->clsFile) {
      JHeader* p = nullptr;
      memcpy(&p, h + 1, sizeof(p));
      return p && isJString(p) ? std::string(jstrData(p), (size_t)p->len) : "";
    }
    if (h->cls == gRt->clsOptional) {
      JHeader* v = nullptr;
      memcpy(&v, h + 1, sizeof(v));
      return v ? ("Optional[" + objectToStdString(v) + "]") : "Optional.empty";
    }
    if (gRt->isAssignableFrom(gRt->clsThrowable, h->cls)) {
      JHeader* msg = nullptr;
      memcpy(&msg, (uint8_t*)h + gRt->clsThrowable->fields[0].offset, sizeof(msg));
      std::string s = h->cls->name;
      for (char& ch : s)
        if (ch == '/')
          ch = '.';
      if (msg && heapKind(msg) == HK_STRING)
        s += ": " + std::string(jstrData(msg), (size_t)msg->len);
      return s;
    }
    if (gRt->isAssignableFrom(gRt->clsEnum, h->cls)) {
      JHeader* nm = nullptr;
      memcpy(&nm, (uint8_t*)h + gRt->clsEnum->fields[0].offset, sizeof(nm));
      if (nm && heapKind(nm) == HK_STRING)
        return std::string(jstrData(nm), (size_t)nm->len);
    }
    if (h->cls == gRt->clsClass && heapKind(h) == HK_CLASS) {
      JClass* tc = ((JClassObjBody*)(h + 1))->target;
      std::string s = tc ? tc->name : "?";
      for (char& ch : s)
        if (ch == '/')
          ch = '.';
      return (tc && tc->isInterface ? "interface " : "class ") + s;
    }
    if (!h->cls->isBuiltin) {
      if (JMethod* m = gRt->findVirtualMethod(h->cls, "toString", "()Ljava/lang/String;")) {
        JVal r = invokeMethod(*gRt, *m->owner, *m, {JVal::ofRef(h)});
        if (r.p() && heapKind((JHeader*)r.p()) == HK_STRING)
          return std::string(jstrData((JHeader*)r.p()), (size_t)((JHeader*)r.p())->len);
        return "null";
      }
    }
  }
  char buf[64];
  snprintf(buf, sizeof(buf), "%s@%lx", h->cls ? h->cls->name.c_str() : "Object", (unsigned long)(uintptr_t)h);
  return buf;
}

static int32_t jvmObjectEquals(void* a, void* b) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (a == b)
    return 1;
  if (!b)
    return 0;
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  if (isJString(ha) && isJString(hb))
    return ha->len == hb->len && memcmp(jstrData(ha), jstrData(hb), (size_t)ha->len) == 0 ? 1 : 0;
  if (gRt && ha->cls && ha->cls == hb->cls) {
    if (ha->cls == gRt->clsInteger)
      return jvmUnboxInt(a) == jvmUnboxInt(b) ? 1 : 0;
    if (ha->cls == gRt->clsLong)
      return jvmUnboxLong(a) == jvmUnboxLong(b) ? 1 : 0;
    if (ha->cls == gRt->clsDouble)
      return jvmUnboxDouble(a) == jvmUnboxDouble(b) ? 1 : 0;
    if (ha->cls == gRt->clsFloat)
      return jvmUnboxFloat(a) == jvmUnboxFloat(b) ? 1 : 0;
    if (ha->cls == gRt->clsBoolean)
      return jvmUnboxBool(a) == jvmUnboxBool(b) ? 1 : 0;
    if (ha->cls == gRt->clsCharacter)
      return jvmUnboxChar(a) == jvmUnboxChar(b) ? 1 : 0;
    if (ha->cls == gRt->clsByte)
      return jvmUnboxByte(a) == jvmUnboxByte(b) ? 1 : 0;
    if (ha->cls == gRt->clsShort)
      return jvmUnboxShort(a) == jvmUnboxShort(b) ? 1 : 0;
    if (ha->cls == gRt->clsBigInteger)
      return jvmBigIntCompareTo(a, b) == 0 ? 1 : 0;
    if (ha->cls == gRt->clsBigDecimal) {
      int32_t sa = *(int32_t*)((uint8_t*)(ha + 1) + 8), sb = *(int32_t*)((uint8_t*)(hb + 1) + 8);
      return sa == sb && jvmBigDecCompareTo(a, b) == 0 ? 1 : 0;
    }
    if (ha->cls == gRt->clsBitSet)
      return bsEquals(a, b) ? 1 : 0;
    if (ha->cls == gRt->clsPath)
      return pathObjStr(a) == pathObjStr(b) ? 1 : 0;
    if (ha->cls == gRt->clsInstant || ha->cls == gRt->clsDuration)
      return memcmp(ha + 1, hb + 1, 12) == 0 ? 1 : 0;
    if (ha->cls == gRt->clsLocalDate || ha->cls == gRt->clsPeriod)
      return memcmp(ha + 1, hb + 1, 12) == 0 ? 1 : 0;
    if (ha->cls == gRt->clsLocalTime)
      return memcmp(ha + 1, hb + 1, 16) == 0 ? 1 : 0;
    if (ha->cls == gRt->clsLocalDateTime)
      return memcmp(ha + 1, hb + 1, 28) == 0 ? 1 : 0;
    if (ha->cls == gRt->clsMapEntry) {
      void *ka = nullptr, *va = nullptr, *kb = nullptr, *vb = nullptr;
      memcpy(&ka, ha + 1, 8);
      memcpy(&va, (uint8_t*)(ha + 1) + 8, 8);
      memcpy(&kb, hb + 1, 8);
      memcpy(&vb, (uint8_t*)(hb + 1) + 8, 8);
      bool keq = ka == kb || (ka && kb && jvmObjectEquals(ka, kb));
      bool veq = va == vb || (va && vb && jvmObjectEquals(va, vb));
      return keq && veq ? 1 : 0;
    }
    if (ha->cls == gRt->clsOptionalInt) {
      uint8_t pa = *((uint8_t*)(ha + 1) + 4), pb = *((uint8_t*)(hb + 1) + 4);
      return pa == pb && (!pa || *(int32_t*)(ha + 1) == *(int32_t*)(hb + 1)) ? 1 : 0;
    }
    if (ha->cls == gRt->clsOptionalLong) {
      uint8_t pa = *((uint8_t*)(ha + 1) + 8), pb = *((uint8_t*)(hb + 1) + 8);
      return pa == pb && (!pa || *(int64_t*)(ha + 1) == *(int64_t*)(hb + 1)) ? 1 : 0;
    }
    if (ha->cls == gRt->clsOptionalDouble) {
      uint8_t pa = *((uint8_t*)(ha + 1) + 8), pb = *((uint8_t*)(hb + 1) + 8);
      return pa == pb && (!pa || *(double*)(ha + 1) == *(double*)(hb + 1)) ? 1 : 0;
    }
    if (ha->cls == gRt->clsOptional) {
      void *va = nullptr, *vb = nullptr;
      memcpy(&va, ha + 1, sizeof(va));
      memcpy(&vb, hb + 1, sizeof(vb));
      if (va == vb)
        return 1;
      if (!va || !vb)
        return 0;
      return jvmObjectEquals(va, vb);
    }
  }
  if (gRt && ha->cls && !ha->cls->isBuiltin) {
    if (JMethod* m = gRt->findVirtualMethod(ha->cls, "equals", "(Ljava/lang/Object;)Z"))
      return invokeMethod(*gRt, *m->owner, *m, {JVal::ofRef(a), JVal::ofRef(b)}).i() ? 1 : 0;
  }
  return 0;
}

static int32_t jvmObjectHashCode(void* a) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* ha = (JHeader*)a;
  if (isJString(ha)) {
    uint32_t h = 0;
    const uint8_t* p = (const uint8_t*)jstrData(ha);
    for (int32_t i = 0; i < ha->len; i++)
      h = h * 31u + p[i];
    return (int32_t)h;
  }
  if (gRt && ha->cls) {
    if (ha->cls == gRt->clsInteger)
      return jvmUnboxInt(a);
    if (ha->cls == gRt->clsLong) {
      uint64_t v = (uint64_t)jvmUnboxLong(a);
      return (int32_t)(v ^ (v >> 32));
    }
    if (ha->cls == gRt->clsDouble) {
      double d = jvmUnboxDouble(a);
      uint64_t v = 0;
      memcpy(&v, &d, 8);
      return (int32_t)(v ^ (v >> 32));
    }
    if (ha->cls == gRt->clsFloat) {
      float f = jvmUnboxFloat(a);
      uint32_t v = 0;
      memcpy(&v, &f, 4);
      return (int32_t)v;
    }
    if (ha->cls == gRt->clsBoolean)
      return jvmUnboxBool(a) ? 1231 : 1237;
    if (ha->cls == gRt->clsCharacter)
      return jvmUnboxChar(a);
    if (ha->cls == gRt->clsByte)
      return jvmUnboxByte(a);
    if (ha->cls == gRt->clsShort)
      return jvmUnboxShort(a);
    if (ha->cls == gRt->clsBigInteger)
      return jvmBigIntHashCode(a);
    if (ha->cls == gRt->clsBigDecimal) {
      JHeader* iv = nullptr;
      memcpy(&iv, ha + 1, 8);
      int32_t sc = *(int32_t*)((uint8_t*)(ha + 1) + 8);
      return (iv ? jvmBigIntHashCode(iv) : 0) * 31 + sc;
    }
    if (ha->cls == gRt->clsPath) {
      std::string s = pathObjStr(a);
      uint32_t h = 0;
      for (char ch : s)
        h = h * 31u + (uint8_t)ch;
      return (int32_t)h;
    }
    if (ha->cls == gRt->clsInstant || ha->cls == gRt->clsDuration) {
      int64_t sec = *(int64_t*)(ha + 1);
      int32_t ns = *(int32_t*)((uint8_t*)(ha + 1) + 8);
      return (int32_t)(sec ^ (sec >> 32)) + 51 * ns;
    }
    if (ha->cls == gRt->clsLocalDate) {
      int32_t* f = (int32_t*)(ha + 1);
      return (f[0] & ~0x7ff) ^ ((f[0] << 11) + (f[1] << 6) + f[2]);
    }
    if (ha->cls == gRt->clsMapEntry) {
      void *k = nullptr, *v = nullptr;
      memcpy(&k, ha + 1, 8);
      memcpy(&v, (uint8_t*)(ha + 1) + 8, 8);
      return (k ? jvmObjectHashCode(k) : 0) ^ (v ? jvmObjectHashCode(v) : 0);
    }
    if (ha->cls == gRt->clsOptional) {
      void* v = nullptr;
      memcpy(&v, ha + 1, sizeof(v));
      return v ? jvmObjectHashCode(v) : 0;
    }
    if (!ha->cls->isBuiltin) {
      if (JMethod* m = gRt->findVirtualMethod(ha->cls, "hashCode", "()I"))
        return invokeMethod(*gRt, *m->owner, *m, {JVal::ofRef(a)}).i();
    }
  }
  uintptr_t u = (uintptr_t)a;
  return (int32_t)(u ^ (u >> 32));
}

static void* jvmObjectGetClass(void* a) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  return jvmClassObj(((JHeader*)a)->cls);
}

static void* jvmStrValChars(void* charArr) {
  if (!charArr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)charArr;
  const uint16_t* src = (const uint16_t*)(h + 1);
  std::string tmp((size_t)h->len, '\0');
  for (int32_t i = 0; i < h->len; i++)
    tmp[(size_t)i] = (char)src[i];
  return jvmNewString(tmp.data(), tmp.size());
}

static void* jvmArrayClone(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  uint32_t hk = heapKind(h);
  size_t elemBytes = (size_t)h->len * atypeSize((uint8_t)hk);
  JHeader* cp = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + elemBytes, hk);
  cp->len = h->len;
  cp->cls = h->cls;
  if (elemBytes)
    memcpy(cp + 1, h + 1, elemBytes);
  return cp;
}

static void* jvmNewLambda(void* infoPtr, const uint64_t* caps, int32_t ncaps) {
  JLambdaInfo* info = (JLambdaInfo*)infoPtr;
  size_t total = sizeof(JHeader) + sizeof(JLambdaBody) + (size_t)ncaps * 8;
  JHeader* h = (JHeader*)gHeap.allocRaw(total, HK_LAMBDA);
  h->len = ncaps;
  h->cls = info->synthCls;
  JLambdaBody* lb = (JLambdaBody*)(h + 1);
  lb->info = info;
  if (ncaps > 0 && caps)
    memcpy(lb + 1, caps, (size_t)ncaps * 8);
  return h;
}

// Class & Enum helpers
static void* jvmClassGetName(void* clsObj) {
  if (!clsObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* tc = ((JClassObjBody*)((JHeader*)clsObj + 1))->target;
  std::string s = tc ? tc->name : "";
  for (char& ch : s)
    if (ch == '/')
      ch = '.';
  return jvmNewString(s.data(), s.size());
}
static void* jvmClassGetSimpleName(void* clsObj) {
  if (!clsObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* tc = ((JClassObjBody*)((JHeader*)clsObj + 1))->target;
  std::string s = tc ? tc->name : "";
  size_t p = s.find_last_of("/$");
  if (p != std::string::npos)
    s = s.substr(p + 1);
  return jvmNewString(s.data(), s.size());
}
static void jvmEnumInit(void* e, void* nm, int32_t ord) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  memcpy((uint8_t*)e + gRt->clsEnum->fields[0].offset, &nm, sizeof(nm));
  memcpy((uint8_t*)e + gRt->clsEnum->fields[1].offset, &ord, 4);
}
static void* jvmEnumName(void* e) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  void* nm = nullptr;
  memcpy(&nm, (uint8_t*)e + gRt->clsEnum->fields[0].offset, sizeof(nm));
  return nm;
}
static int32_t jvmEnumOrdinal(void* e) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  int32_t ord = 0;
  memcpy(&ord, (uint8_t*)e + gRt->clsEnum->fields[1].offset, 4);
  return ord;
}
static int32_t jvmEnumCompareTo(void* a, void* b) {
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  return jvmEnumOrdinal(a) - jvmEnumOrdinal(b);
}

// String methods
static int32_t jvmStrLen(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)s)->len;
}
static int32_t jvmStrCharAt(void* s, int32_t idx) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if ((uint32_t)idx >= (uint32_t)h->len)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(idx));
  return ((const uint8_t*)jstrData(h))[idx];
}
static void* jvmStrConcat(void* a, void* b) {
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  size_t la = (size_t)ha->len, lb = (size_t)hb->len;
  JHeader* r = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + la + lb + 1, HK_STRING);
  r->len = (int32_t)(la + lb);
  r->cls = gRt->clsString;
  char* dst = (char*)(r + 1);
  if (la)
    memcpy(dst, jstrData(ha), la);
  if (lb)
    memcpy(dst + la, jstrData(hb), lb);
  dst[la + lb] = '\0';
  return r;
}
static void* jvmStrSub1(void* s, int32_t begin) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if (begin < 0 || begin > h->len)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(begin));
  return jvmNewString(jstrData(h) + begin, (size_t)(h->len - begin));
}
static void* jvmStrSub2(void* s, int32_t begin, int32_t end) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if (begin < 0 || end > h->len || begin > end)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(begin));
  return jvmNewString(jstrData(h) + begin, (size_t)(end - begin));
}
static void* jvmStrValI(int32_t v) {
  std::string s = std::to_string(v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValL(int64_t v) {
  std::string s = std::to_string((long long)v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValF(float v) {
  std::string s = javaFloatToString(v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValD(double v) {
  std::string s = javaDoubleToString(v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValZ(int32_t v) { return v ? jvmNewString("true", 4) : jvmNewString("false", 5); }
static void* jvmStrValC(int32_t v) {
  char c = (char)v;
  return jvmNewString(&c, 1);
}
static void* jvmStrValObj(void* o) { return jvmObjectToString(o); }
static int32_t jvmStrIndexOfC(void* s, int32_t ch, int32_t from) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)jstrData(h);
  if (from < 0)
    from = 0;
  for (int32_t i = from; i < h->len; i++)
    if (p[i] == (uint8_t)ch)
      return i;
  return -1;
}
static int32_t jvmStrLastIndexOfC(void* s, int32_t ch, int32_t from) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)jstrData(h);
  if (from >= h->len)
    from = h->len - 1;
  for (int32_t i = from; i >= 0; i--)
    if (p[i] == (uint8_t)ch)
      return i;
  return -1;
}
static int32_t jvmStrIndexOfS(void* s, void* sub, int32_t from) {
  if (!s || !sub)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string_view sv(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string_view needle(jstrData((JHeader*)sub), (size_t)((JHeader*)sub)->len);
  if (from < 0)
    from = 0;
  if ((size_t)from > sv.size())
    return needle.empty() ? (int32_t)sv.size() : -1;
  size_t pos = sv.find(needle, (size_t)from);
  return pos == std::string_view::npos ? -1 : (int32_t)pos;
}
static int32_t jvmStrLastIndexOfS(void* s, void* sub) {
  if (!s || !sub)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string_view sv(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string_view needle(jstrData((JHeader*)sub), (size_t)((JHeader*)sub)->len);
  size_t pos = sv.rfind(needle);
  return pos == std::string_view::npos ? -1 : (int32_t)pos;
}
static int32_t jvmStrStartsWith(void* s, void* pfx, int32_t off) {
  if (!s || !pfx)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *hs = (JHeader*)s, *hp = (JHeader*)pfx;
  if (off < 0 || off + hp->len > hs->len)
    return 0;
  return memcmp(jstrData(hs) + off, jstrData(hp), (size_t)hp->len) == 0 ? 1 : 0;
}
static int32_t jvmStrEndsWith(void* s, void* sfx) {
  if (!s || !sfx)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *hs = (JHeader*)s, *hp = (JHeader*)sfx;
  if (hp->len > hs->len)
    return 0;
  return memcmp(jstrData(hs) + (hs->len - hp->len), jstrData(hp), (size_t)hp->len) == 0 ? 1 : 0;
}
static void* jvmStrTrim(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)jstrData(h);
  int32_t lo = 0, hi = h->len;
  while (lo < hi && p[lo] <= 0x20)
    lo++;
  while (hi > lo && p[hi - 1] <= 0x20)
    hi--;
  return (lo == 0 && hi == h->len) ? s : jvmNewString((const char*)p + lo, (size_t)(hi - lo));
}
static bool isJavaWs(uint32_t cp) {
  return cp == ' ' || (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x1f) ||
         cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a && cp != 0x2007) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x205f || cp == 0x3000;
}
static size_t utf8LeadWsLen(const uint8_t* p, size_t n) {
  size_t i = 0;
  while (i < n) {
    uint8_t c = p[i];
    if (c < 0x80) {
      if (!isJavaWs(c))
        break;
      i++;
    } else if ((c & 0xe0) == 0xc0 && i + 1 < n) {
      uint32_t cp = ((uint32_t)(c & 0x1f) << 6) | (p[i + 1] & 0x3f);
      if (!isJavaWs(cp))
        break;
      i += 2;
    } else if ((c & 0xf0) == 0xe0 && i + 2 < n) {
      uint32_t cp = ((uint32_t)(c & 0x0f) << 12) | ((uint32_t)(p[i + 1] & 0x3f) << 6) | (p[i + 2] & 0x3f);
      if (!isJavaWs(cp))
        break;
      i += 3;
    } else
      break;
  }
  return i;
}
static size_t utf8TrailWsPos(const uint8_t* p, size_t lo, size_t hi) {
  while (hi > lo) {
    size_t st = hi - 1;
    while (st > lo && (p[st] & 0xc0) == 0x80)
      st--;
    uint8_t c = p[st];
    size_t clen = hi - st;
    uint32_t cp = 0;
    if (clen == 1 && c < 0x80)
      cp = c;
    else if (clen == 2 && (c & 0xe0) == 0xc0)
      cp = ((uint32_t)(c & 0x1f) << 6) | (p[st + 1] & 0x3f);
    else if (clen == 3 && (c & 0xf0) == 0xe0)
      cp = ((uint32_t)(c & 0x0f) << 12) | ((uint32_t)(p[st + 1] & 0x3f) << 6) | (p[st + 2] & 0x3f);
    else
      break;
    if (!isJavaWs(cp))
      break;
    hi = st;
  }
  return hi;
}
static void* jvmStrStrip(void* s, int32_t mode) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)jstrData(h);
  size_t n = (size_t)h->len;
  size_t lo = (mode == 0 || mode == 1) ? utf8LeadWsLen(p, n) : 0;
  size_t hi = (mode == 0 || mode == 2) ? utf8TrailWsPos(p, lo, n) : n;
  return (lo == 0 && hi == n) ? s : jvmNewString((const char*)p + lo, hi - lo);
}
static int32_t jvmStrIsBlank(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)jstrData(h);
  return utf8LeadWsLen(p, (size_t)h->len) == (size_t)h->len ? 1 : 0;
}
static void* jvmStrRepeat(void* s, int32_t count) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (count < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "count is negative");
  JHeader* h = (JHeader*)s;
  if (count == 0 || h->len == 0)
    return jvmNewString("", 0);
  if (count == 1)
    return s;
  size_t len = (size_t)h->len, total = len * (size_t)count;
  JHeader* r = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + total + 1, HK_STRING);
  r->len = (int32_t)total;
  r->cls = gRt->clsString;
  const char* src = jstrData(h);
  char* dst = (char*)(r + 1);
  for (int32_t i = 0; i < count; i++)
    memcpy(dst + (size_t)i * len, src, len);
  dst[total] = '\0';
  return r;
}
static void* jvmStrGetBytes(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  JHeader* arr = (JHeader*)jvmNewArray(8, h->len);
  if (h->len > 0)
    memcpy(arr + 1, jstrData(h), (size_t)h->len);
  return arr;
}
static int32_t jvmStrContains(void* s, void* sub) {
  if (!s || !sub)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string t = objectToStdString(sub);
  std::string_view sv(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  return sv.find(t) != std::string_view::npos ? 1 : 0;
}
static int32_t jvmStrEqualsIgnoreCase(void* a, void* b) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (!b || !isJString((JHeader*)b))
    return 0;
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  if (ha->len != hb->len)
    return 0;
  const char *pa = jstrData(ha), *pb = jstrData(hb);
  for (int32_t i = 0; i < ha->len; i++) {
    char ca = pa[i], cb = pb[i];
    if (ca >= 'A' && ca <= 'Z')
      ca = (char)(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z')
      cb = (char)(cb - 'A' + 'a');
    if (ca != cb)
      return 0;
  }
  return 1;
}
static void* jvmStrToCase(void* s, int32_t upper) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  std::string out(jstrData(h), (size_t)h->len);
  for (char& ch : out)
    if (upper && ch >= 'a' && ch <= 'z')
      ch = (char)(ch - 'a' + 'A');
    else if (!upper && ch >= 'A' && ch <= 'Z')
      ch = (char)(ch - 'A' + 'a');
  return jvmNewString(out.data(), out.size());
}
static void* jvmStrReplaceC(void* s, int32_t oldC, int32_t newC) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  std::string out(jstrData(h), (size_t)h->len);
  for (char& ch : out)
    if ((uint8_t)ch == (uint8_t)oldC)
      ch = (char)newC;
  return jvmNewString(out.data(), out.size());
}
static void* jvmStrReplaceS(void* s, void* tgt, void* rep) {
  if (!s || !tgt || !rep)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string src(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string t = objectToStdString(tgt), r = objectToStdString(rep);
  if (t.empty())
    return s;
  std::string out;
  size_t pos = 0;
  while (pos < src.size()) {
    size_t f = src.find(t, pos);
    if (f == std::string::npos) {
      out.append(src, pos, src.size() - pos);
      break;
    }
    out.append(src, pos, f - pos);
    out.append(r);
    pos = f + t.size();
  }
  return jvmNewString(out.data(), out.size());
}
static void* jvmStrSplit(void* s, void* delimObj) {
  if (!s || !delimObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string src(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string delim(jstrData((JHeader*)delimObj), (size_t)((JHeader*)delimObj)->len);
  std::vector<std::string> parts;
  if (delim == "\\s+") {
    size_t i = 0;
    while (i < src.size()) {
      while (i < src.size() && (src[i] == ' ' || src[i] == '\t' || src[i] == '\n' || src[i] == '\r'))
        i++;
      size_t st = i;
      while (i < src.size() && src[i] != ' ' && src[i] != '\t' && src[i] != '\n' && src[i] != '\r')
        i++;
      if (i > st)
        parts.push_back(src.substr(st, i - st));
    }
  } else if (delim.empty()) {
    for (char ch : src)
      parts.emplace_back(1, ch);
  } else {
    size_t pos = 0;
    while (true) {
      size_t f = src.find(delim, pos);
      if (f == std::string::npos) {
        parts.push_back(src.substr(pos));
        break;
      }
      parts.push_back(src.substr(pos, f - pos));
      pos = f + delim.size();
    }
    while (!parts.empty() && parts.back().empty())
      parts.pop_back();
  }
  JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/String;"), (int32_t)parts.size());
  JHeader** el = (JHeader**)(arr + 1);
  for (size_t i = 0; i < parts.size(); i++)
    el[i] = jvmNewString(parts[i].data(), parts[i].size());
  return arr;
}
static void* jvmStrToCharArray(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  JHeader* arr = (JHeader*)jvmNewArray(5, h->len);
  uint16_t* dst = (uint16_t*)(arr + 1);
  const uint8_t* src = (const uint8_t*)jstrData(h);
  for (int32_t i = 0; i < h->len; i++)
    dst[i] = src[i];
  return arr;
}
static int32_t jvmStrCompareTo(void* a, void* b) {
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  int32_t n = std::min(ha->len, hb->len);
  int c = memcmp(jstrData(ha), jstrData(hb), (size_t)n);
  return c != 0 ? c : (ha->len - hb->len);
}

// StringBuilder
static void* jvmSbNew() {
  JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + sizeof(JStrBufBody));
  h->kind = HK_STRBUF;
  h->len = 0;
  h->cls = gRt ? gRt->clsStringBuilder : nullptr;
  return h;
}
static void jvmSbEnsure(JHeader* sbObj, size_t extra) {
  JStrBufBody* sb = (JStrBufBody*)(sbObj + 1);
  size_t need = (size_t)sb->count + extra;
  size_t curCap = sb->buf ? (size_t)sb->buf->len : 0;
  if (need <= curCap)
    return;
  size_t newCap = std::max<size_t>(std::max<size_t>(curCap * 2, 32), need);
  JHeader* nb = (JHeader*)jvmNewArray(8, (int32_t)newCap);
  if (sb->buf && sb->count > 0)
    memcpy(nb + 1, sb->buf + 1, (size_t)sb->count);
  sb->buf = nb;
}
static void* jvmSbAppendBytes(void* sbPtr, const char* data, size_t len) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* sbObj = (JHeader*)sbPtr;
  if (len) {
    jvmSbEnsure(sbObj, len);
    JStrBufBody* sb = (JStrBufBody*)(sbObj + 1);
    memcpy((char*)(sb->buf + 1) + sb->count, data, len);
    sb->count += (int32_t)len;
  }
  return sbPtr;
}
static void* jvmSbInitStr(void* sbPtr, void* strPtr) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)sbPtr;
  h->kind = HK_STRBUF;
  JStrBufBody* sb = (JStrBufBody*)(h + 1);
  sb->buf = nullptr;
  sb->count = 0;
  if (strPtr) {
    std::string s = objectToStdString(strPtr);
    jvmSbAppendBytes(sbPtr, s.data(), s.size());
  }
  return sbPtr;
}
static void* jvmSbAppendObj(void* sbPtr, void* obj) {
  if (obj && isJString((JHeader*)obj)) {
    JHeader* sh = (JHeader*)obj;
    return jvmSbAppendBytes(sbPtr, jstrData(sh), (size_t)sh->len);
  }
  std::string s = objectToStdString(obj);
  return jvmSbAppendBytes(sbPtr, s.data(), s.size());
}
static void* jvmSbAppendI(void* sbPtr, int32_t v) {
  char buf[16];
  char* p = buf + sizeof(buf);
  uint32_t uv = v < 0 ? (uint32_t)(-(int64_t)v) : (uint32_t)v;
  do {
    *--p = (char)('0' + (uv % 10u));
    uv /= 10u;
  } while (uv);
  if (v < 0)
    *--p = '-';
  return jvmSbAppendBytes(sbPtr, p, (size_t)(buf + sizeof(buf) - p));
}
static void* jvmSbAppendL(void* sbPtr, int64_t v) {
  char buf[24];
  char* p = buf + sizeof(buf);
  uint64_t uv = v < 0 ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
  do {
    *--p = (char)('0' + (uv % 10ULL));
    uv /= 10ULL;
  } while (uv);
  if (v < 0)
    *--p = '-';
  return jvmSbAppendBytes(sbPtr, p, (size_t)(buf + sizeof(buf) - p));
}
static void* jvmSbAppendF(void* sbPtr, float v) {
  std::string s = javaFloatToString(v);
  return jvmSbAppendBytes(sbPtr, s.data(), s.size());
}
static void* jvmSbAppendD(void* sbPtr, double v) {
  std::string s = javaDoubleToString(v);
  return jvmSbAppendBytes(sbPtr, s.data(), s.size());
}
static void* jvmSbAppendZ(void* sbPtr, int32_t v) {
  return jvmSbAppendBytes(sbPtr, v ? "true" : "false", v ? 4 : 5);
}
static void* jvmSbAppendC(void* sbPtr, int32_t v) {
  char c = (char)v;
  return jvmSbAppendBytes(sbPtr, &c, 1);
}
static void* jvmSbToString(void* sbPtr) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JStrBufBody* sb = (JStrBufBody*)((JHeader*)sbPtr + 1);
  if (!sb->buf || sb->count <= 0)
    return jvmNewString("", 0);
  return jvmNewString((const char*)(sb->buf + 1), (size_t)sb->count);
}
static void* jvmSbAppendChars(void* sbPtr, void* charArr) {
  if (!charArr)
    return jvmSbAppendBytes(sbPtr, "null", 4);
  JHeader* h = (JHeader*)charArr;
  const uint16_t* src = (const uint16_t*)(h + 1);
  std::string tmp((size_t)h->len, '\0');
  for (int32_t i = 0; i < h->len; i++)
    tmp[(size_t)i] = (char)src[i];
  return jvmSbAppendBytes(sbPtr, tmp.data(), tmp.size());
}
static int32_t jvmSbLen(void* sbPtr) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JStrBufBody*)((JHeader*)sbPtr + 1))->count;
}
static void jvmSbSetLen(void* sbPtr, int32_t n) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (n < 0)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(n));
  JStrBufBody* sb = (JStrBufBody*)((JHeader*)sbPtr + 1);
  if (n > sb->count) {
    jvmSbEnsure((JHeader*)sbPtr, (size_t)(n - sb->count));
    memset((char*)(sb->buf + 1) + sb->count, 0, (size_t)(n - sb->count));
  }
  sb->count = n;
}
static int32_t jvmSbCharAt(void* sbPtr, int32_t idx) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JStrBufBody* sb = (JStrBufBody*)((JHeader*)sbPtr + 1);
  if ((uint32_t)idx >= (uint32_t)sb->count)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(idx));
  return ((const uint8_t*)(sb->buf + 1))[idx];
}

// Java Formatter (for PrintStream.printf/format and String.format)
static std::string javaFormat(const char* fmt, size_t fmtLen, JHeader* argsArr) {
  std::string out;
  out.reserve(fmtLen + 32);
  int32_t nArgs = argsArr ? argsArr->len : 0;
  JHeader** args = argsArr ? (JHeader**)(argsArr + 1) : nullptr;
  int32_t argIdx = 0;

  for (size_t i = 0; i < fmtLen;) {
    if (fmt[i] != '%') {
      out.push_back(fmt[i++]);
      continue;
    }
    i++;
    if (i >= fmtLen)
      break;
    if (fmt[i] == '%') {
      out.push_back('%');
      i++;
      continue;
    }
    if (fmt[i] == 'n') {
      out.push_back('\n');
      i++;
      continue;
    }
    // Parse optional arg index (e.g. 1$), flags, width, .precision, conversion.
    std::string spec = "%";
    int32_t explicitIdx = -1;
    size_t save = i;
    while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9')
      i++;
    if (i > save && i < fmtLen && fmt[i] == '$') {
      explicitIdx = (int32_t)strtol(fmt + save, nullptr, 10) - 1;
      i++;
    } else
      i = save;

    while (i < fmtLen && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '0' || fmt[i] == '#' || fmt[i] == ',')) {
      if (fmt[i] != ',')
        spec.push_back(fmt[i]);
      i++;
    }
    while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9')
      spec.push_back(fmt[i++]);
    if (i < fmtLen && fmt[i] == '.') {
      spec.push_back(fmt[i++]);
      while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9')
        spec.push_back(fmt[i++]);
    }
    if (i >= fmtLen)
      break;
    char conv = fmt[i++];
    int32_t idx = explicitIdx >= 0 ? explicitIdx : argIdx++;
    JHeader* arg = (idx >= 0 && idx < nArgs) ? args[idx] : nullptr;

    char buf[256];
    if (conv == 'd' || conv == 'x' || conv == 'X' || conv == 'o') {
      long long val = 0;
      if (arg && gRt) {
        if (arg->cls == gRt->clsInteger)
          val = jvmUnboxInt(arg);
        else if (arg->cls == gRt->clsLong)
          val = (long long)jvmUnboxLong(arg);
        else if (arg->cls == gRt->clsCharacter)
          val = jvmUnboxChar(arg);
      }
      spec += "ll";
      spec.push_back(conv);
      int n = snprintf(buf, sizeof(buf), spec.c_str(), val);
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else if (conv == 'f' || conv == 'e' || conv == 'E' || conv == 'g' || conv == 'G') {
      double val = 0.0;
      if (arg && gRt) {
        if (arg->cls == gRt->clsDouble)
          val = jvmUnboxDouble(arg);
        else if (arg->cls == gRt->clsFloat)
          val = (double)jvmUnboxFloat(arg);
        else if (arg->cls == gRt->clsInteger)
          val = (double)jvmUnboxInt(arg);
        else if (arg->cls == gRt->clsLong)
          val = (double)jvmUnboxLong(arg);
      }
      spec.push_back(conv);
      int n = snprintf(buf, sizeof(buf), spec.c_str(), val);
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else if (conv == 'c' || conv == 'C') {
      int ch = arg && gRt && arg->cls == gRt->clsCharacter ? jvmUnboxChar(arg)
               : arg && gRt && arg->cls == gRt->clsInteger ? jvmUnboxInt(arg)
                                                           : '?';
      spec.push_back('c');
      int n = snprintf(buf, sizeof(buf), spec.c_str(), ch);
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else if (conv == 'b' || conv == 'B') {
      bool b = false;
      if (arg)
        b = (gRt && arg->cls == gRt->clsBoolean) ? (jvmUnboxBool(arg) != 0) : true;
      std::string s = b ? (conv == 'B' ? "TRUE" : "true") : (conv == 'B' ? "FALSE" : "false");
      spec.push_back('s');
      int n = snprintf(buf, sizeof(buf), spec.c_str(), s.c_str());
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else {
      std::string s = objectToStdString(arg);
      if (conv == 'S')
        for (char& ch : s)
          if (ch >= 'a' && ch <= 'z')
            ch = (char)(ch - 'a' + 'A');
      spec.push_back('s');
      if (spec == "%s")
        out += s;
      else {
        int n = snprintf(buf, sizeof(buf), spec.c_str(), s.c_str());
        if (n > 0)
          out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
      }
    }
  }
  return out;
}

static FILE* psStream(void* ps) {
  if (!ps)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ps == gSystemErr ? stderr : stdout;
}
template <bool NL>
static void jvmPrintI(void* ps, int32_t v) { fprintf(psStream(ps), NL ? "%d\n" : "%d", v); }
template <bool NL>
static void jvmPrintL(void* ps, int64_t v) { fprintf(psStream(ps), NL ? "%lld\n" : "%lld", (long long)v); }
template <bool NL>
static void jvmPrintF(void* ps, float v) { fprintf(psStream(ps), NL ? "%s\n" : "%s", javaFloatToString(v).c_str()); }
template <bool NL>
static void jvmPrintD(void* ps, double v) { fprintf(psStream(ps), NL ? "%s\n" : "%s", javaDoubleToString(v).c_str()); }
template <bool NL>
static void jvmPrintZ(void* ps, int32_t v) { fprintf(psStream(ps), NL ? "%s\n" : "%s", v ? "true" : "false"); }
template <bool NL>
static void jvmPrintC(void* ps, int32_t v) { fprintf(psStream(ps), NL ? "%c\n" : "%c", (char)v); }
template <bool NL>
static void jvmPrintObj(void* ps, void* o) { fprintf(psStream(ps), NL ? "%s\n" : "%s", objectToStdString(o).c_str()); }
static void jvmPrintlnV(void* ps) { fputc('\n', psStream(ps)); }
static void* jvmPrintf(void* ps, void* fmtObj, void* argsObj) {
  if (!fmtObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* fh = (JHeader*)fmtObj;
  std::string s = javaFormat(jstrData(fh), (size_t)fh->len, (JHeader*)argsObj);
  fwrite(s.data(), 1, s.size(), psStream(ps));
  return ps;
}
static void* jvmStringFormat(void* fmtObj, void* argsObj) {
  if (!fmtObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* fh = (JHeader*)fmtObj;
  std::string s = javaFormat(jstrData(fh), (size_t)fh->len, (JHeader*)argsObj);
  return jvmNewString(s.data(), s.size());
}

// System / Arrays / Parse / Math helpers
static void jvmArrayCopy(void* src, int32_t srcPos, void* dst, int32_t dstPos, int32_t length) {
  if (!src || !dst)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *hs = (JHeader*)src, *hd = (JHeader*)dst;
  if (srcPos < 0 || dstPos < 0 || length < 0 || srcPos + length > hs->len || dstPos + length > hd->len)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "arraycopy");
  uint32_t esz = atypeSize((uint8_t)heapKind(hs));
  memmove((uint8_t*)(hd + 1) + (size_t)dstPos * esz, (uint8_t*)(hs + 1) + (size_t)srcPos * esz, (size_t)length * esz);
}
static int64_t jvmNanoTime() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int64_t jvmCurrentTimeMillis() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

template <typename T, typename V>
static void jvmArraysFill(void* arr, V val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if constexpr (sizeof(T) == 1) {
    if (h->len > 0)
      memset(h + 1, (int)(uint8_t)val, (size_t)h->len);
  } else {
    T* p = (T*)(h + 1);
    for (int32_t i = 0; i < h->len; i++)
      p[i] = (T)val;
  }
}
template <typename T, typename V>
static void jvmArraysFillRange(void* arr, int32_t from, int32_t to, V val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (from < 0 || to > h->len || from > to)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "fill");
  if constexpr (sizeof(T) == 1) {
    if (to > from)
      memset((uint8_t*)(h + 1) + from, (int)(uint8_t)val, (size_t)(to - from));
  } else {
    T* p = (T*)(h + 1);
    for (int32_t i = from; i < to; i++)
      p[i] = (T)val;
  }
}
static void* jvmArraysCopyOf(void* arr, int32_t newLen) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (newLen < 0)
    jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(newLen));
  JHeader* h = (JHeader*)arr;
  uint32_t hk = heapKind(h);
  uint32_t esz = atypeSize((uint8_t)hk);
  JHeader* dst = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + (size_t)newLen * esz, hk);
  dst->len = newLen;
  dst->cls = h->cls;
  int32_t copyN = std::min(h->len, newLen);
  if (copyN > 0)
    memcpy(dst + 1, h + 1, (size_t)copyN * esz);
  return dst;
}
template <typename T>
static void jvmArraysSort(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  T* p = (T*)(h + 1);
  std::sort(p, p + h->len);
}
template <typename T>
static void jvmArraysSortRange(void* arr, int32_t from, int32_t to) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (from < 0 || to > h->len || from > to)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "sort");
  T* p = (T*)(h + 1);
  std::sort(p + from, p + to);
}
static int32_t jvmArraysEquals(void* a, void* b) {
  if (a == b)
    return 1;
  if (!a || !b)
    return 0;
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  uint32_t hka = heapKind(ha);
  if (hka != heapKind(hb) || ha->len != hb->len)
    return 0;
  if (hka == HK_REF_ARRAY) {
    void **pa = (void**)(ha + 1), **pb = (void**)(hb + 1);
    for (int32_t i = 0; i < ha->len; i++) {
      if (pa[i] == pb[i])
        continue;
      if (!pa[i] || !pb[i] || !jvmObjectEquals(pa[i], pb[i]))
        return 0;
    }
    return 1;
  }
  return memcmp(ha + 1, hb + 1, (size_t)ha->len * atypeSize((uint8_t)hka)) == 0 ? 1 : 0;
}
static void* jvmArraysToString(void* arr) {
  if (!arr)
    return jvmNewString("null", 4);
  JHeader* h = (JHeader*)arr;
  uint32_t hk = heapKind(h);
  std::string out = "[";
  for (int32_t i = 0; i < h->len; i++) {
    if (i)
      out += ", ";
    if (hk == 4)
      out += ((const uint8_t*)(h + 1))[i] ? "true" : "false";
    else if (hk == 5)
      out.push_back((char)((const uint16_t*)(h + 1))[i]);
    else if (hk == 6)
      out += javaFloatToString(((const float*)(h + 1))[i]);
    else if (hk == 7)
      out += javaDoubleToString(((const double*)(h + 1))[i]);
    else if (hk == 8)
      out += std::to_string(((const int8_t*)(h + 1))[i]);
    else if (hk == 9)
      out += std::to_string(((const int16_t*)(h + 1))[i]);
    else if (hk == 10)
      out += std::to_string(((const int32_t*)(h + 1))[i]);
    else if (hk == 11)
      out += std::to_string((long long)((const int64_t*)(h + 1))[i]);
    else
      out += objectToStdString(((void**)(h + 1))[i]);
  }
  out.push_back(']');
  return jvmNewString(out.data(), out.size());
}

// --- java/util/ArrayList & java/util/Iterator ---
struct JArrayListFields {
  JHeader* data;
  int32_t size;
};
struct JItrFields {
  JHeader* arr;
  int32_t idx;
  int32_t len;
};
static_assert(offsetof(JArrayListFields, data) == 0 && offsetof(JArrayListFields, size) == 8, "JArrayListFields");
static_assert(offsetof(JItrFields, arr) == 0 && offsetof(JItrFields, idx) == 8 && offsetof(JItrFields, len) == 12, "JItrFields");
static JArrayListFields* alBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JArrayListFields*)((JHeader*)p + 1);
}
static void jvmAlInit(void* al, int32_t cap) {
  if (cap < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", std::to_string(cap));
  JArrayListFields* b = alBody(al);
  b->size = 0;
  b->data = cap > 0 ? (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), cap) : nullptr;
}
static void jvmAlEnsure(void* al, int32_t need) {
  JArrayListFields* b = alBody(al);
  int32_t cap = b->data ? b->data->len : 0;
  if (need <= cap)
    return;
  int32_t newCap = std::max(std::max(cap * 2, 10), need);
  JHeader* na = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), newCap);
  if (b->data && b->size > 0)
    memcpy(na + 1, b->data + 1, (size_t)b->size * sizeof(void*));
  b->data = na;
}
static int32_t jvmAlAdd(void* al, void* elem) {
  JArrayListFields* b = alBody(al);
  jvmAlEnsure(al, b->size + 1);
  ((void**)(b->data + 1))[b->size++] = elem;
  return 1;
}
static void jvmAlAddAt(void* al, int32_t idx, void* elem) {
  JArrayListFields* b = alBody(al);
  if (idx < 0 || idx > b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  jvmAlEnsure(al, b->size + 1);
  void** el = (void**)(b->data + 1);
  if (idx < b->size)
    memmove(el + idx + 1, el + idx, (size_t)(b->size - idx) * sizeof(void*));
  el[idx] = elem;
  b->size++;
}
static void* jvmAlGet(void* al, int32_t idx) {
  JArrayListFields* b = alBody(al);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  return ((void**)(b->data + 1))[idx];
}
static void* jvmAlSet(void* al, int32_t idx, void* elem) {
  JArrayListFields* b = alBody(al);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  void** el = (void**)(b->data + 1);
  void* old = el[idx];
  el[idx] = elem;
  return old;
}
static int32_t jvmAlSize(void* al) { return alBody(al)->size; }
static int32_t jvmAlIsEmpty(void* al) { return alBody(al)->size == 0 ? 1 : 0; }
static void jvmAlClear(void* al) {
  JArrayListFields* b = alBody(al);
  if (b->data && b->size > 0)
    memset(b->data + 1, 0, (size_t)b->size * sizeof(void*));
  b->size = 0;
}
static void* jvmAlRemoveAt(void* al, int32_t idx) {
  JArrayListFields* b = alBody(al);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  void** el = (void**)(b->data + 1);
  void* old = el[idx];
  if (idx + 1 < b->size)
    memmove(el + idx, el + idx + 1, (size_t)(b->size - idx - 1) * sizeof(void*));
  el[--b->size] = nullptr;
  return old;
}
static int32_t jvmAlIndexOf(void* al, void* elem) {
  JArrayListFields* b = alBody(al);
  if (!b->data)
    return -1;
  void** el = (void**)(b->data + 1);
  for (int32_t i = 0; i < b->size; i++) {
    if (el[i] == elem)
      return i;
    if (elem && el[i] && jvmObjectEquals(elem, el[i]))
      return i;
  }
  return -1;
}
static int32_t jvmAlContains(void* al, void* elem) { return jvmAlIndexOf(al, elem) >= 0 ? 1 : 0; }
static int32_t jvmAlRemoveObj(void* al, void* elem) {
  int32_t idx = jvmAlIndexOf(al, elem);
  if (idx < 0)
    return 0;
  jvmAlRemoveAt(al, idx);
  return 1;
}
static void* jvmAlToArray(void* al) {
  JArrayListFields* b = alBody(al);
  JHeader* res = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), b->size);
  if (b->data && b->size > 0)
    memcpy(res + 1, b->data + 1, (size_t)b->size * sizeof(void*));
  return res;
}
static void* jvmAlToArrayT(void* al, void* dstObj) {
  JArrayListFields* b = alBody(al);
  JHeader* dst = (JHeader*)dstObj;
  if (!dst)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (dst->len < b->size)
    dst = (JHeader*)jvmNewRefArray(dst->cls, b->size);
  if (b->data && b->size > 0)
    memcpy(dst + 1, b->data + 1, (size_t)b->size * sizeof(void*));
  if (dst->len > b->size)
    ((void**)(dst + 1))[b->size] = nullptr;
  return dst;
}
static void* jvmMakeItr(JHeader* arr, int32_t len) {
  JHeader* itr = jvmNewObjRaw(gRt->clsItr);
  JItrFields* f = (JItrFields*)(itr + 1);
  f->arr = arr;
  f->idx = 0;
  f->len = len;
  return itr;
}
static void* jvmAlIterator(void* al) {
  JArrayListFields* b = alBody(al);
  return jvmMakeItr(b->data, b->size);
}
static int32_t jvmItrHasNext(void* itr) {
  if (!itr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JItrFields* f = (JItrFields*)((JHeader*)itr + 1);
  return f->idx < f->len ? 1 : 0;
}
static void* jvmItrNext(void* itr) {
  if (!itr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JItrFields* f = (JItrFields*)((JHeader*)itr + 1);
  if (f->idx >= f->len || !f->arr)
    jvmThrowNew("java/util/NoSuchElementException", "");
  return ((void**)(f->arr + 1))[f->idx++];
}

// --- java/util/HashMap & java/util/HashSet ---
struct JHashMapFields {
  JHeader* keys;
  JHeader* vals;
  JHeader* hashes;
  JHeader* states;
  int32_t size;
  int32_t used;
};
static_assert(offsetof(JHashMapFields, size) == 32 && offsetof(JHashMapFields, used) == 36, "JHashMapFields");
struct JHashSetFields {
  JHeader* map;
};
static JHashMapFields* hmBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JHashMapFields*)((JHeader*)p + 1);
}
static uint32_t hmKeyHash(void* k) {
  if (!k)
    return 0;
  uint32_t h = (uint32_t)jvmObjectHashCode(k);
  return h ^ (h >> 16);
}
static bool hmKeyEq(void* a, void* b) {
  if (a == b)
    return true;
  if (!a || !b)
    return false;
  return jvmObjectEquals(a, b) != 0;
}
static void jvmHmAllocTable(void* hm, int32_t cap) {
  int32_t p2 = 16;
  while (p2 < cap && p2 < (1 << 28))
    p2 <<= 1;
  JHashMapFields* b = hmBody(hm);
  b->keys = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), p2);
  b->vals = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), p2);
  b->hashes = (JHeader*)jvmNewArray(10, p2);
  b->states = (JHeader*)jvmNewArray(8, p2);
  b->size = 0;
  b->used = 0;
}
static void jvmHmInit(void* hm, int32_t cap) {
  JHashMapFields* b = hmBody(hm);
  b->keys = b->vals = b->hashes = b->states = nullptr;
  b->size = b->used = 0;
  if (cap > 0)
    jvmHmAllocTable(hm, cap);
}
static void jvmHmRehash(void* hm, int32_t newCap) {
  JHashMapFields* b = hmBody(hm);
  JHeader *ok = b->keys, *ov = b->vals, *oh = b->hashes, *os = b->states;
  int32_t oldCap = ok ? ok->len : 0;
  jvmHmAllocTable(hm, newCap);
  if (!ok)
    return;
  uint32_t mask = (uint32_t)b->keys->len - 1u;
  void **nk = (void**)(b->keys + 1), **nv = (void**)(b->vals + 1);
  int32_t* nh = (int32_t*)(b->hashes + 1);
  uint8_t* ns = (uint8_t*)(b->states + 1);
  void **pk = (void**)(ok + 1), **pv = (void**)(ov + 1);
  int32_t* ph = (int32_t*)(oh + 1);
  uint8_t* ps = (uint8_t*)(os + 1);
  for (int32_t i = 0; i < oldCap; i++) {
    if (ps[i] != 1)
      continue;
    uint32_t h = (uint32_t)ph[i];
    uint32_t slot = h & mask;
    while (ns[slot] == 1)
      slot = (slot + 1) & mask;
    nk[slot] = pk[i];
    nv[slot] = pv[i];
    nh[slot] = (int32_t)h;
    ns[slot] = 1;
    b->size++;
    b->used++;
  }
}
static void* jvmHmPut(void* hm, void* k, void* v) {
  JHashMapFields* b = hmBody(hm);
  if (!b->keys)
    jvmHmAllocTable(hm, 16);
  else if ((b->used + 1) * 4 >= b->keys->len * 3) {
    // Reclaim tombstones in-place (or shrink) when live load is low instead of blindly doubling.
    int32_t curCap = b->keys->len;
    int32_t newCap = ((b->size + 1) * 2 >= curCap)                 ? curCap * 2
                     : (curCap > 16 && (b->size + 1) * 8 < curCap) ? curCap / 2
                                                                   : curCap;
    jvmHmRehash(hm, newCap);
  }
  uint32_t h = hmKeyHash(k);
  uint32_t mask = (uint32_t)b->keys->len - 1u;
  void **ks = (void**)(b->keys + 1), **vs = (void**)(b->vals + 1);
  int32_t* hs = (int32_t*)(b->hashes + 1);
  uint8_t* st = (uint8_t*)(b->states + 1);
  uint32_t slot = h & mask;
  int32_t firstTomb = -1;
  while (true) {
    uint8_t s = st[slot];
    if (s == 0) {
      uint32_t dst = firstTomb >= 0 ? (uint32_t)firstTomb : slot;
      if (firstTomb < 0)
        b->used++;
      ks[dst] = k;
      vs[dst] = v;
      hs[dst] = (int32_t)h;
      st[dst] = 1;
      b->size++;
      return nullptr;
    }
    if (s == 1 && (uint32_t)hs[slot] == h && hmKeyEq(ks[slot], k)) {
      void* old = vs[slot];
      vs[slot] = v;
      return old;
    }
    if (s == 2 && firstTomb < 0)
      firstTomb = (int32_t)slot;
    slot = (slot + 1) & mask;
  }
}
static int32_t jvmHmFindSlot(void* hm, void* k) {
  JHashMapFields* b = hmBody(hm);
  if (!b->keys || b->size == 0)
    return -1;
  uint32_t h = hmKeyHash(k);
  uint32_t mask = (uint32_t)b->keys->len - 1u;
  void** ks = (void**)(b->keys + 1);
  int32_t* hs = (int32_t*)(b->hashes + 1);
  uint8_t* st = (uint8_t*)(b->states + 1);
  uint32_t slot = h & mask;
  while (true) {
    uint8_t s = st[slot];
    if (s == 0)
      return -1;
    if (s == 1 && (uint32_t)hs[slot] == h && hmKeyEq(ks[slot], k))
      return (int32_t)slot;
    slot = (slot + 1) & mask;
  }
}
static void* jvmHmGet(void* hm, void* k) {
  int32_t slot = jvmHmFindSlot(hm, k);
  return slot >= 0 ? ((void**)(hmBody(hm)->vals + 1))[slot] : nullptr;
}
static void* jvmHmGetOrDefault(void* hm, void* k, void* def) {
  int32_t slot = jvmHmFindSlot(hm, k);
  return slot >= 0 ? ((void**)(hmBody(hm)->vals + 1))[slot] : def;
}
static int32_t jvmHmContainsKey(void* hm, void* k) { return jvmHmFindSlot(hm, k) >= 0 ? 1 : 0; }
static void* jvmHmRemove(void* hm, void* k) {
  int32_t slot = jvmHmFindSlot(hm, k);
  if (slot < 0)
    return nullptr;
  JHashMapFields* b = hmBody(hm);
  void* old = ((void**)(b->vals + 1))[slot];
  ((void**)(b->keys + 1))[slot] = nullptr;
  ((void**)(b->vals + 1))[slot] = nullptr;
  ((uint8_t*)(b->states + 1))[slot] = 2;
  b->size--;
  return old;
}
static int32_t jvmHmSize(void* hm) { return hmBody(hm)->size; }
static int32_t jvmHmIsEmpty(void* hm) { return hmBody(hm)->size == 0 ? 1 : 0; }
static void jvmHmClear(void* hm) {
  JHashMapFields* b = hmBody(hm);
  if (b->keys) {
    int32_t n = b->keys->len;
    memset(b->keys + 1, 0, (size_t)n * sizeof(void*));
    memset(b->vals + 1, 0, (size_t)n * sizeof(void*));
    memset(b->states + 1, 0, (size_t)n);
  }
  b->size = 0;
  b->used = 0;
}
static void* jvmHmExtractList(void* hm, bool takeVals) {
  JHashMapFields* b = hmBody(hm);
  JHeader* list = jvmNewObjRaw(gRt->clsArrayList);
  jvmAlInit(list, b->size);
  if (b->keys && b->size > 0) {
    int32_t n = b->keys->len;
    void** src = (void**)((takeVals ? b->vals : b->keys) + 1);
    uint8_t* st = (uint8_t*)(b->states + 1);
    for (int32_t i = 0; i < n; i++)
      if (st[i] == 1)
        jvmAlAdd(list, src[i]);
  }
  return list;
}
static void* jvmHmKeySet(void* hm) { return jvmHmExtractList(hm, false); }
static void* jvmHmValues(void* hm) { return jvmHmExtractList(hm, true); }

static JHeader* hsMap(void* hs) {
  if (!hs)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHashSetFields* f = (JHashSetFields*)((JHeader*)hs + 1);
  if (!f->map) {
    f->map = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(f->map, 16);
  }
  return f->map;
}
static void jvmHsInit(void* hs, int32_t cap) {
  if (!hs)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHashSetFields* f = (JHashSetFields*)((JHeader*)hs + 1);
  f->map = jvmNewObjRaw(gRt->clsHashMap);
  jvmHmInit(f->map, cap);
}
static int32_t jvmHsAdd(void* hs, void* elem) {
  JHeader* m = hsMap(hs);
  int32_t prev = hmBody(m)->size;
  jvmHmPut(m, elem, m);
  return hmBody(m)->size > prev ? 1 : 0;
}
static int32_t jvmHsContains(void* hs, void* elem) { return jvmHmContainsKey(hsMap(hs), elem); }
static int32_t jvmHsRemove(void* hs, void* elem) {
  JHeader* m = hsMap(hs);
  int32_t prev = hmBody(m)->size;
  jvmHmRemove(m, elem);
  return hmBody(m)->size < prev ? 1 : 0;
}
static int32_t jvmHsSize(void* hs) { return jvmHmSize(hsMap(hs)); }
static int32_t jvmHsIsEmpty(void* hs) { return jvmHmIsEmpty(hsMap(hs)); }
static void jvmHsClear(void* hs) { jvmHmClear(hsMap(hs)); }
static void* jvmHsIterator(void* hs) { return jvmAlIterator(jvmHmKeySet(hsMap(hs))); }

// --- java/util/Random (exact Java SE 48-bit LCG specification) ---
static uint64_t& rngSeed(void* r) {
  if (!r)
    jvmThrowNew("java/lang/NullPointerException", "");
  return *(uint64_t*)((uint8_t*)r + gRt->clsRandom->fields[0].offset);
}
static void jvmRngSetSeed(void* r, int64_t seed) {
  rngSeed(r) = ((uint64_t)seed ^ 0x5DEECE66DULL) & ((1ULL << 48) - 1ULL);
}
static void jvmRngInitDefault(void* r) {
  static uint64_t uniq = 8682522807148012ULL;
  uniq *= 1181783497276652981ULL;
  jvmRngSetSeed(r, (int64_t)(uniq ^ (uint64_t)jvmNanoTime()));
}
static int32_t jvmRngNext(void* r, int32_t bits) {
  uint64_t& s = rngSeed(r);
  s = (s * 0x5DEECE66DULL + 0xBULL) & ((1ULL << 48) - 1ULL);
  return (int32_t)(s >> (48 - bits));
}
static int32_t jvmRngNextInt(void* r) { return jvmRngNext(r, 32); }
static int32_t jvmRngNextIntBound(void* r, int32_t bound) {
  if (bound <= 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "bound must be positive");
  if ((bound & -bound) == bound)
    return (int32_t)(((int64_t)bound * (int64_t)jvmRngNext(r, 31)) >> 31);
  int32_t bits, val;
  do {
    bits = jvmRngNext(r, 31);
    val = bits % bound;
  } while (bits - val + (bound - 1) < 0);
  return val;
}
static int64_t jvmRngNextLong(void* r) {
  int64_t hi = (int64_t)jvmRngNext(r, 32);
  int64_t lo = (int64_t)jvmRngNext(r, 32);
  return (hi << 32) + lo;
}
static double jvmRngNextDouble(void* r) {
  int64_t hi = (int64_t)jvmRngNext(r, 26);
  int64_t lo = (int64_t)jvmRngNext(r, 27);
  return (double)((hi << 27) + lo) * (1.0 / (double)(1ULL << 53));
}
static float jvmRngNextFloat(void* r) { return (float)jvmRngNext(r, 24) / (float)(1u << 24); }
static int32_t jvmRngNextBool(void* r) { return jvmRngNext(r, 1) != 0 ? 1 : 0; }

static int32_t jvmParseInt(void* sObj) {
  if (!sObj)
    jvmThrowNew("java/lang/NumberFormatException", "null");
  const char* s = jstrData((JHeader*)sObj);
  char* end = nullptr;
  long v = strtol(s, &end, 10);
  if (!s || s == end || *end != '\0')
    jvmThrowNew("java/lang/NumberFormatException", s ? s : "null");
  return (int32_t)v;
}
static int64_t jvmParseLong(void* sObj) {
  if (!sObj)
    jvmThrowNew("java/lang/NumberFormatException", "null");
  const char* s = jstrData((JHeader*)sObj);
  char* end = nullptr;
  long long v = strtoll(s, &end, 10);
  if (!s || s == end || *end != '\0')
    jvmThrowNew("java/lang/NumberFormatException", s ? s : "null");
  return (int64_t)v;
}
static double jvmParseDouble(void* sObj) {
  if (!sObj)
    jvmThrowNew("java/lang/NumberFormatException", "null");
  const char* s = jstrData((JHeader*)sObj);
  char* end = nullptr;
  double v = strtod(s, &end);
  if (!s || s == end || *end != '\0')
    jvmThrowNew("java/lang/NumberFormatException", s ? s : "null");
  return v;
}

static float jvmFrem(float a, float b) { return fmodf(a, b); }
static double jvmDrem(double a, double b) { return fmod(a, b); }
static double jvmSin(double x) { return sin(x); }
static double jvmCos(double x) { return cos(x); }
static double jvmTan(double x) { return tan(x); }
static double jvmPow(double a, double b) { return pow(a, b); }
static double jvmLog(double x) { return log(x); }
static double jvmExp(double x) { return exp(x); }
static double jvmAtan2(double y, double x) { return atan2(y, x); }
static int64_t jvmMathRoundD(double x) { return std::isnan(x) ? 0 : (int64_t)floor(x + 0.5); }
static int32_t jvmMathRoundF(float x) { return std::isnan(x) ? 0 : (int32_t)floorf(x + 0.5f); }
static double jvmMathMinD(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0 && b == 0.0)
    return (std::signbit(a) || std::signbit(b)) ? -0.0 : 0.0;
  return a < b ? a : b;
}
static double jvmMathMaxD(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0 && b == 0.0)
    return (std::signbit(a) && std::signbit(b)) ? -0.0 : 0.0;
  return a > b ? a : b;
}
static float jvmMathMinF(float a, float b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0f && b == 0.0f)
    return (std::signbit(a) || std::signbit(b)) ? -0.0f : 0.0f;
  return a < b ? a : b;
}
static float jvmMathMaxF(float a, float b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0f && b == 0.0f)
    return (std::signbit(a) && std::signbit(b)) ? -0.0f : 0.0f;
  return a > b ? a : b;
}

static void jvmHostClinit(void* clsPtr) {
  if (gRt && clsPtr)
    jvmEnsureClinit(*gRt, (JClass*)clsPtr);
}

// --- Dispatch helpers (Interpreter <-> JIT bridge & dynamic virtual dispatch) ---

static bool callJitFn(JMethod* m, const std::vector<JVal>& args, JVal& out) {
  if (!m || !m->jitFn)
    return false;
  size_t n = args.size();
  bool allIntRef = true;
  for (const JVal& a : args)
    if (a.ty == JT_FLOAT || a.ty == JT_DOUBLE)
      allIntRef = false;
  if (allIntRef && n <= 6) {
    intptr_t a[6] = {};
    for (size_t i = 0; i < n; i++)
      a[i] = (intptr_t)args[i].u;
    if (m->ret == JT_VOID) {
      ((void (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = {};
    } else if (m->ret == JT_DOUBLE) {
      double r = ((double (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = JVal::ofDouble(r);
    } else if (m->ret == JT_FLOAT) {
      float r = ((float (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = JVal::ofFloat(r);
    } else {
      intptr_t r = ((intptr_t (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = m->ret == JT_INT ? JVal::ofInt((int32_t)r) : m->ret == JT_LONG ? JVal::ofLong((int64_t)r)
                                                                           : JVal::ofRef((void*)r);
    }
    return true;
  }
  return false;
}

static JVal invokeMethod(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args) {
  JVal r;
  if (rt.jitEnabled && m.jitFn && callJitFn(&m, args, r))
    return r;
  return interpret(rt, cls, m, args);
}

static void jvmEnsureClinit(JvmRuntime& rt, JClass* cls) {
  if (!cls || cls->clinitDone)
    return;
  bool mt = gMultiThreaded.load(std::memory_order_acquire);
  if (mt)
    pthread_mutex_lock(&gRtMutex);
  if (cls->clinitDone) {
    if (mt)
      pthread_mutex_unlock(&gRtMutex);
    return;
  }
  cls->clinitDone = true;
  if (mt)
    pthread_mutex_unlock(&gRtMutex);
  if (cls->superCls)
    jvmEnsureClinit(rt, cls->superCls);
  if (JMethod* cm = rt.findOwnMethod(cls, "<clinit>", "()V"))
    if (!cm->code.empty())
      invokeMethod(rt, *cls, *cm, {});
}

// Universal JIT -> runtime trampoline for un-devirtualized virtual/interface or interpreted calls.
static uint64_t jvmInvokeMethodRaw(void* clsPtr, void* methodPtr, uint64_t* rawArgs, int32_t nargs) {
  JClass* cls = (JClass*)clsPtr;
  JMethod* m = (JMethod*)methodPtr;
  std::vector<JVal> args((size_t)nargs);
  size_t off = 0;
  if (!m->isStatic) {
    if (!rawArgs[0])
      jvmThrowOob(0, 0, 0);
    args[off++] = JVal::ofRef((void*)(uintptr_t)rawArgs[0]);
  }
  for (size_t i = 0; i < m->params.size() && off + i < (size_t)nargs; i++) {
    JType t = m->params[i];
    uint64_t raw = rawArgs[off + i];
    args[off + i] = JVal{raw, t};
  }
  JVal res = invokeMethod(*gRt, *cls, *m, args);
  return res.u;
}

static bool tryBuiltinCall(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                           const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out);

static bool tryBuiltinCallHierarchy(JvmRuntime& rt, JClass* dynCls, const std::string& mn, const std::string& md,
                                    const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  for (JClass* cur = dynCls; cur; cur = cur->superCls)
    if (tryBuiltinCall(rt, cur->name, mn, md, ca, pRaw, out))
      return true;
  std::vector<JClass*> q;
  for (JClass* cur = dynCls; cur; cur = cur->superCls)
    for (JClass* ic : cur->interfaces)
      q.push_back(ic);
  for (size_t i = 0; i < q.size(); i++) {
    JClass* ic = q[i];
    if (tryBuiltinCall(rt, ic->name, mn, md, ca, pRaw, out))
      return true;
    for (JClass* sup : ic->interfaces)
      q.push_back(sup);
  }
  return false;
}

static bool jvmInvokeAnnoProxy(void* obj, const char* name, const char* desc, JVal& out);

static JVal invokeLambda(JvmRuntime& rt, JHeader* lambdaObj, const std::vector<JVal>& samArgs) {
  JLambdaBody* lb = (JLambdaBody*)(lambdaObj + 1);
  JLambdaInfo* info = lb->info;
  uint64_t* caps = (uint64_t*)(lb + 1);

  const std::vector<char>& implRaw = info->implRaw;
  JType implRet = info->implRet;

  std::vector<JVal> callArgs;
  JHeader* newInst = nullptr;
  if (info->implKind == 8) {
    if (!info->implCls)
      info->implCls = rt.resolveClass(info->implClsName);
    newInst = jvmNewObjRaw(info->implCls);
    callArgs.push_back(JVal::ofRef(newInst));
  }
  for (size_t i = 0; i < info->capTypes.size(); i++)
    callArgs.push_back(JVal{caps[i], info->capTypes[i]});

  bool implHasRecv = (info->implKind != 6 && info->implKind != 8);
  size_t capOffset = info->capTypes.size();
  for (size_t i = 0; i < samArgs.size(); i++) {
    JVal v = samArgs[i];
    size_t pos = capOffset + i;
    char wantRaw = (implHasRecv && pos == 0) ? 'L' : (pos - (implHasRecv ? 1 : 0) < implRaw.size() ? implRaw[pos - (implHasRecv ? 1 : 0)] : 'L');
    // Unbox if SAM parameter was erased Object and target expects a primitive.
    if (v.ty == JT_REF && wantRaw != 'L' && wantRaw != '[') {
      if (wantRaw == 'I')
        v = JVal::ofInt(jvmUnboxInt(v.p()));
      else if (wantRaw == 'J')
        v = JVal::ofLong(jvmUnboxLong(v.p()));
      else if (wantRaw == 'D')
        v = JVal::ofDouble(jvmUnboxDouble(v.p()));
      else if (wantRaw == 'F')
        v = JVal::ofFloat(jvmUnboxFloat(v.p()));
      else if (wantRaw == 'Z')
        v = JVal::ofInt(jvmUnboxBool(v.p()));
      else if (wantRaw == 'C')
        v = JVal::ofInt(jvmUnboxChar(v.p()));
    } else if (v.ty != JT_REF && (wantRaw == 'L' || wantRaw == '[')) {
      char haveRaw = i < info->samRaw.size() ? info->samRaw[i] : 'I';
      if (haveRaw == 'Z')
        v = JVal::ofRef(jvmBoxBool(v.i()));
      else if (haveRaw == 'C')
        v = JVal::ofRef(jvmBoxChar(v.i()));
      else if (v.ty == JT_INT)
        v = JVal::ofRef(jvmBoxInt(v.i()));
      else if (v.ty == JT_LONG)
        v = JVal::ofRef(jvmBoxLong(v.l()));
      else if (v.ty == JT_DOUBLE)
        v = JVal::ofRef(jvmBoxDouble(v.d()));
      else if (v.ty == JT_FLOAT)
        v = JVal::ofRef(jvmBoxFloat(v.f()));
    }
    callArgs.push_back(v);
  }

  JVal res;
  JMethod* targetM = info->implMethod;
  if ((info->implKind == 5 || info->implKind == 9) && !callArgs.empty() && callArgs[0].p()) {
    JClass* dc = ((JHeader*)callArgs[0].p())->cls;
    if (dc && !dc->isBuiltin)
      if (JMethod* vm = rt.findVirtualMethod(dc, info->implMethodName, info->implMethodDesc))
        targetM = vm;
  }
  if (targetM) {
    res = invokeMethod(rt, *targetM->owner, *targetM, callArgs);
  } else {
    bool ok = tryBuiltinCall(rt, info->implClsName, info->implMethodName, info->implMethodDesc, callArgs, implRaw, res);
    if (!ok) {
      fprintf(stderr, "jvm: unresolved lambda target %s.%s%s\n", info->implClsName.c_str(), info->implMethodName.c_str(), info->implMethodDesc.c_str());
      exit(1);
    }
  }
  if (info->implKind == 8)
    return JVal::ofRef(newInst);

  // Box or unbox return value if SAM return differs from implMethod return.
  if (info->samRet == JT_REF && implRet != JT_REF && implRet != JT_VOID) {
    char retRaw = info->implMethodDesc.back();
    if (retRaw == 'Z')
      res = JVal::ofRef(jvmBoxBool(res.i()));
    else if (retRaw == 'C')
      res = JVal::ofRef(jvmBoxChar(res.i()));
    else if (implRet == JT_INT)
      res = JVal::ofRef(jvmBoxInt(res.i()));
    else if (implRet == JT_LONG)
      res = JVal::ofRef(jvmBoxLong(res.l()));
    else if (implRet == JT_DOUBLE)
      res = JVal::ofRef(jvmBoxDouble(res.d()));
    else if (implRet == JT_FLOAT)
      res = JVal::ofRef(jvmBoxFloat(res.f()));
  } else if (info->samRet != JT_REF && info->samRet != JT_VOID && implRet == JT_REF) {
    if (info->samRetRaw == 'Z')
      res = JVal::ofInt(jvmUnboxBool(res.p()));
    else if (info->samRetRaw == 'C')
      res = JVal::ofInt(jvmUnboxChar(res.p()));
    else if (info->samRet == JT_INT)
      res = JVal::ofInt(jvmUnboxInt(res.p()));
    else if (info->samRet == JT_LONG)
      res = JVal::ofLong(jvmUnboxLong(res.p()));
    else if (info->samRet == JT_DOUBLE)
      res = JVal::ofDouble(jvmUnboxDouble(res.p()));
    else if (info->samRet == JT_FLOAT)
      res = JVal::ofFloat(jvmUnboxFloat(res.p()));
  }
  return res;
}

static uint64_t jvmInvokeVirtualRaw(void* obj, const char* name, const char* desc, uint64_t* rawArgs, int32_t nargs, uint32_t vtableIdx = ~0u) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)obj;
  if (heapKind(h) == HK_LAMBDA) {
    JLambdaBody* lb = (JLambdaBody*)(h + 1);
    if (lb->info && lb->info->samName == name && lb->info->samDesc == desc) {
      std::vector<JVal> samArgs;
      for (size_t i = 0; i < lb->info->samParams.size() && (int32_t)(i + 1) < nargs; i++)
        samArgs.push_back(JVal{rawArgs[i + 1], lb->info->samParams[i]});
      return invokeLambda(*gRt, h, samArgs).u;
    }
  }
  JClass* dynCls = h->cls;
  if (!dynCls)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (dynCls == gRt->clsAnnoProxy) {
    JVal aout;
    if (jvmInvokeAnnoProxy(obj, name, desc, aout))
      return aout.u;
  }
  if (dynCls->isArray && std::string_view(name) == "clone")
    return (uint64_t)(uintptr_t)jvmArrayClone(obj);
  if (vtableIdx < dynCls->vtableMethods.size())
    if (JMethod* vm = dynCls->vtableMethods[vtableIdx])
      return jvmInvokeMethodRaw(vm->owner, vm, rawArgs, nargs);
  if (JMethod* m = gRt->findVirtualMethod(dynCls, name, desc))
    return jvmInvokeMethodRaw(m->owner, m, rawArgs, nargs);
  // Check built-in hierarchy (classes + implemented interfaces)
  std::vector<JType> pty;
  std::vector<char> pRaw;
  JType rty = JT_VOID;
  parseMethodDesc(desc, pty, rty, &pRaw);
  std::vector<JVal> ca((size_t)nargs);
  ca[0] = JVal::ofRef(obj);
  for (size_t i = 0; i < pty.size() && (int32_t)(i + 1) < nargs; i++)
    ca[i + 1] = JVal{rawArgs[i + 1], pty[i]};
  JVal out;
  if (tryBuiltinCallHierarchy(*gRt, dynCls, name, desc, ca, pRaw, out))
    return out.u;
  fprintf(stderr, "jvm: AbstractMethodError: %s.%s%s\n", dynCls->name.c_str(), name, desc);
  exit(1);
}

static uint64_t jvmBuiltinCallRaw(const char* cn, const char* mn, const char* md, uint64_t* rawArgs, int32_t nargs) {
  std::vector<JType> pty;
  std::vector<char> pRaw;
  JType rty = JT_VOID;
  parseMethodDesc(md, pty, rty, &pRaw);
  std::vector<JVal> ca((size_t)nargs);
  size_t off = (size_t)nargs > pty.size() ? 1 : 0;
  if (off)
    ca[0] = JVal::ofRef((void*)(uintptr_t)rawArgs[0]);
  for (size_t i = 0; i < pty.size() && off + i < (size_t)nargs; i++)
    ca[off + i] = JVal{rawArgs[off + i], pty[i]};
  JVal out;
  if (tryBuiltinCall(*gRt, cn, mn, md, ca, pRaw, out))
    return out.u;
  fprintf(stderr, "jvm: unresolved builtin %s.%s%s\n", cn, mn, md);
  exit(1);
}

// Generic host-call dispatcher (shared by JIT try-host bridge and interpreter builtin table).
static uint64_t invokeHostRaw(void* fn, const uint64_t* args, int32_t nargs, uint32_t sigCode) {
  // sigCode: bits 0..1 = retKind (0=V,1=W,2=F32,3=F64), bits 2+2*i = arg i kind (0=W,1=F32,2=F64).
  uint32_t rk = sigCode & 3u;
  uint32_t amask = sigCode >> 2;
  uint64_t res = 0;
  intptr_t a[6] = {};
  for (int i = 0; i < nargs && i < 6; i++)
    a[i] = (intptr_t)args[i];
  auto asF = [&](int i) {
    float v = 0;
    uint32_t b = (uint32_t)args[i];
    memcpy(&v, &b, 4);
    return v;
  };
  auto asD = [&](int i) { return vmBitsToF64(args[i]); };
  auto retF = [](float f) -> uint64_t {
    uint32_t b = 0;
    memcpy(&b, &f, 4);
    return b;
  };
  if (amask == 0) {
    if (rk == 0)
      ((void (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))fn)(a[0], a[1], a[2], a[3], a[4], a[5]);
    else if (rk == 1)
      res = (uint64_t)((intptr_t (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))fn)(a[0], a[1], a[2], a[3], a[4], a[5]);
    else if (rk == 2)
      res = retF(((float (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))fn)(a[0], a[1], a[2], a[3], a[4], a[5]));
    else
      res = vmF64Bits(((double (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))fn)(a[0], a[1], a[2], a[3], a[4], a[5]));
  } else if (nargs == 1 && (amask & 3u) == 1) {
    if (rk == 1)
      res = (uint64_t)((intptr_t (*)(float))fn)(asF(0));
    else if (rk == 2)
      res = retF(((float (*)(float))fn)(asF(0)));
  } else if (nargs == 1 && (amask & 3u) == 2) {
    if (rk == 1)
      res = (uint64_t)((intptr_t (*)(double))fn)(asD(0));
    else if (rk == 3)
      res = vmF64Bits(((double (*)(double))fn)(asD(0)));
  } else if (nargs == 2 && amask == (1u | (1u << 2))) {
    res = retF(((float (*)(float, float))fn)(asF(0), asF(1)));
  } else if (nargs == 2 && amask == (2u | (2u << 2))) {
    res = vmF64Bits(((double (*)(double, double))fn)(asD(0), asD(1)));
  } else if (nargs == 2 && amask == (1u << 2)) {
    if (rk == 0)
      ((void (*)(intptr_t, float))fn)(a[0], asF(1));
    else
      res = (uint64_t)((intptr_t (*)(intptr_t, float))fn)(a[0], asF(1));
  } else if (nargs == 2 && amask == (2u << 2)) {
    if (rk == 0)
      ((void (*)(intptr_t, double))fn)(a[0], asD(1));
    else
      res = (uint64_t)((intptr_t (*)(intptr_t, double))fn)(a[0], asD(1));
  } else if (nargs == 4 && amask == (2u << 6)) {
    ((void (*)(intptr_t, intptr_t, intptr_t, double))fn)(a[0], a[1], a[2], asD(3));
  }
  return res;
}

// Exception-catching JIT call bridges (only used inside JITted try blocks).
template <typename Fn>
static uint64_t withExcFrame(Fn&& body) {
  ExcFrame ef;
  ef.prev = gExcTop;
  ef.savedInterp = gInterpTop;
  ef.savedSyncDepth = gSyncStack.size();
  gExcTop = &ef;
  if (setjmp(ef.jb) != 0) {
    gExcTop = ef.prev;
    return 0;
  }
  uint64_t r = body();
  gExcTop = ef.prev;
  return r;
}

static uint64_t jvmTryInvokeMethodRaw(void* clsPtr, void* methodPtr, uint64_t* rawArgs, int32_t nargs) {
  return withExcFrame([&] { return jvmInvokeMethodRaw(clsPtr, methodPtr, rawArgs, nargs); });
}
static uint64_t jvmTryInvokeVirtualRaw(void* obj, const char* name, const char* desc, uint64_t* rawArgs, int32_t nargs, uint32_t vtableIdx = ~0u) {
  return withExcFrame([&] { return jvmInvokeVirtualRaw(obj, name, desc, rawArgs, nargs, vtableIdx); });
}
static uint64_t jvmTryBuiltinCallRaw(const char* cn, const char* mn, const char* md, uint64_t* rawArgs, int32_t nargs) {
  return withExcFrame([&] { return jvmBuiltinCallRaw(cn, mn, md, rawArgs, nargs); });
}
static uint64_t jvmTryHostCall(void* fn, uint64_t* args, int32_t nargs, uint32_t sigCode) {
  return withExcFrame([&] { return invokeHostRaw(fn, args, nargs, sigCode); });
}

// --- Multi-Threading: java/lang/Thread (pthread-backed) ---

struct JThreadFields {
  JHeader* target;
  JHeader* name;
  int64_t handle;
  uint8_t alive;
  uint8_t started;
};
static_assert(offsetof(JThreadFields, handle) == 16 && offsetof(JThreadFields, alive) == 24 && offsetof(JThreadFields, started) == 25, "JThreadFields");

struct JThreadState {
  pthread_t tid{};
  JHeader* threadObj = nullptr;
  JvmRuntime* rt = nullptr;
  pthread_mutex_t mtx;
  pthread_cond_t doneCv;
  bool finished = false;
  bool joined = false;
  bool created = false;
  JThreadState() {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&doneCv, nullptr);
  }
  ~JThreadState() {
    pthread_cond_destroy(&doneCv);
    pthread_mutex_destroy(&mtx);
  }
};

static std::vector<std::unique_ptr<JThreadState>> gThreadStates;
static std::atomic<int32_t> gNextThreadId{0};

static JThreadFields* threadBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JThreadFields*)((JHeader*)p + 1);
}

static void jvmThreadInit(void* th, void* target, void* name) {
  JThreadFields* f = threadBody(th);
  f->target = (JHeader*)target;
  if (name) {
    f->name = (JHeader*)name;
  } else {
    std::string nm = "Thread-" + std::to_string(gNextThreadId.fetch_add(1));
    f->name = jvmNewString(nm.data(), nm.size());
  }
  f->handle = 0;
  f->alive = 0;
  f->started = 0;
}

static void jvmThreadRun(void* th) {
  JThreadFields* f = threadBody(th);
  if (f->target) {
    uint64_t arg = (uint64_t)(uintptr_t)f->target;
    jvmInvokeVirtualRaw(f->target, "run", "()V", &arg, 1);
  }
}

static void* jvmThreadEntry(void* arg) {
  volatile int stackAnchor = 0;
  gStackBottom = (uintptr_t)&stackAnchor;
  gInterpTop = nullptr;
  gExcTop = nullptr;
  gPendingExc = nullptr;
  gSyncStack.clear();

  JThreadState* st = (JThreadState*)arg;
  gCurThread = st->threadObj;
  JThreadFields* f = threadBody(st->threadObj);

  ExcFrame ef;
  ef.prev = nullptr;
  ef.savedInterp = nullptr;
  ef.savedSyncDepth = 0;
  gExcTop = &ef;
  if (setjmp(ef.jb) != 0) {
    std::string tname = f->name && heapKind(f->name) == HK_STRING ? std::string(jstrData(f->name), (size_t)f->name->len) : "Thread";
    fprintf(stderr, "Exception in thread \"%s\" ", tname.c_str());
    jvmThrowablePrintStackTrace(gPendingExc, stderr);
    gPendingExc = nullptr;
  } else {
    uint64_t selfArg = (uint64_t)(uintptr_t)st->threadObj;
    jvmInvokeVirtualRaw(st->threadObj, "run", "()V", &selfArg, 1);
  }
  gExcTop = nullptr;

  pthread_mutex_lock(&st->mtx);
  f->alive = 0;
  st->finished = true;
  pthread_cond_broadcast(&st->doneCv);
  pthread_mutex_unlock(&st->mtx);

  gLiveThreads.fetch_sub(1, std::memory_order_release);
  return nullptr;
}

static void jvmThreadStart(void* th) {
  JThreadFields* f = threadBody(th);
  if (f->started)
    jvmThrowNew("java/lang/IllegalThreadStateException", "Thread already started");
  f->started = 1;
  f->alive = 1;

  // Transition allocator to multi-threaded mode and disable lock-free fastBump before spawning.
  jvmEnterMultiThreaded();
  pthread_mutex_lock(&gHeapMutex);
  gThreadRoots.push_back((JHeader*)th);
  pthread_mutex_unlock(&gHeapMutex);

  pthread_mutex_lock(&gRtMutex);
  auto st = std::make_unique<JThreadState>();
  st->threadObj = (JHeader*)th;
  st->rt = gRt;
  JThreadState* stPtr = st.get();
  gThreadStates.push_back(std::move(st));
  pthread_mutex_unlock(&gRtMutex);

  f->handle = (int64_t)(uintptr_t)stPtr;
  gLiveThreads.fetch_add(1, std::memory_order_acq_rel);
  if (pthread_create(&stPtr->tid, nullptr, jvmThreadEntry, stPtr) != 0) {
    gLiveThreads.fetch_sub(1, std::memory_order_release);
    f->alive = 0;
    jvmThrowNew("java/lang/RuntimeException", "pthread_create failed");
  }
  stPtr->created = true;
}

static void jvmThreadJoin(void* th, int64_t timeoutMs) {
  if (timeoutMs < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "timeout value is negative");
  JThreadFields* f = threadBody(th);
  JThreadState* st = (JThreadState*)(uintptr_t)f->handle;
  if (!st || !st->created)
    return;
  pthread_mutex_lock(&st->mtx);
  if (timeoutMs == 0) {
    while (!st->finished)
      pthread_cond_wait(&st->doneCv, &st->mtx);
  } else if (!st->finished) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeoutMs / 1000;
    ts.tv_nsec += (timeoutMs % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
      ts.tv_sec++;
      ts.tv_nsec -= 1000000000L;
    }
    pthread_cond_timedwait(&st->doneCv, &st->mtx, &ts);
  }
  bool doJoin = st->finished && !st->joined;
  if (doJoin)
    st->joined = true;
  pthread_mutex_unlock(&st->mtx);
  if (doJoin)
    pthread_join(st->tid, nullptr);
}

static void jvmThreadSleep(int64_t ms) {
  if (ms < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "timeout value is negative");
  if (ms == 0) {
    sched_yield();
    return;
  }
  struct timespec ts;
  ts.tv_sec = ms / 1000;
  ts.tv_nsec = (ms % 1000) * 1000000L;
  nanosleep(&ts, nullptr);
}

static void* jvmThreadCurrent() {
  if (!gCurThread && gRt) {
    JHeader* th = jvmNewObjRaw(gRt->clsThread);
    JHeader* nm = jvmNewString("main", 4);
    jvmThreadInit(th, nullptr, nm);
    threadBody(th)->alive = 1;
    threadBody(th)->started = 1;
    gCurThread = th;
  }
  return gCurThread;
}

// --- Annotations Proxy, Java 16+ Record ObjectMethods & Java 21 SwitchBootstraps ---

struct JAnnoProxyFields {
  int64_t typeCls;
  int64_t annoPtr;
};

static JHeader* jvmMakeAnnoProxy(const JAnnotation& a) {
  JHeader* h = jvmNewObjRaw(gRt->clsAnnoProxy);
  JAnnoProxyFields* f = (JAnnoProxyFields*)(h + 1);
  JClass* tc = gRt->resolveClass(a.typeName);
  if (!tc)
    tc = gRt->addBuiltin(a.typeName, gRt->clsObject, true);
  f->typeCls = (int64_t)(uintptr_t)tc;
  f->annoPtr = (int64_t)(uintptr_t)&a;
  return h;
}

static JHeader* jvmAnnoArrayFromVec(const std::vector<JAnnotation>& vec) {
  JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/annotation/Annotation;"), (int32_t)vec.size());
  JHeader** el = (JHeader**)(arr + 1);
  for (size_t i = 0; i < vec.size(); i++)
    el[i] = jvmMakeAnnoProxy(vec[i]);
  return arr;
}

static JHeader* jvmFindAnnoInVec(const std::vector<JAnnotation>& vec, JClass* targetCls) {
  if (!targetCls)
    jvmThrowNew("java/lang/NullPointerException", "");
  for (const JAnnotation& a : vec)
    if (a.typeName == targetCls->name)
      return jvmMakeAnnoProxy(a);
  return nullptr;
}

static JVal jvmAnnoValToJVal(const JAnnoVal& v) {
  switch (v.tag) {
  case 'B':
  case 'C':
  case 'I':
  case 'S':
  case 'Z': return JVal::ofInt((int32_t)v.i64);
  case 'J': return JVal::ofLong(v.i64);
  case 'F': return JVal::ofFloat(v.f32);
  case 'D': return JVal::ofDouble(v.f64);
  case 's': return JVal::ofRef(jvmNewString(v.str.data(), v.str.size()));
  case 'c': {
    size_t pos = 0;
    return JVal::ofRef(jvmClassObj(descriptorToClass(*gRt, v.str, pos)));
  }
  case 'e': {
    std::string cn = v.str;
    if (cn.size() >= 2 && cn[0] == 'L' && cn.back() == ';')
      cn = cn.substr(1, cn.size() - 2);
    if (JClass* ec = gRt->resolveClass(cn)) {
      jvmEnsureClinit(*gRt, ec);
      if (JField* ef = gRt->findField(ec, v.str2))
        return JVal::ofRef((void*)(uintptr_t)ec->statics[ef->offset]);
    }
    return JVal::ofRef(nullptr);
  }
  case '[': {
    JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), (int32_t)v.arr.size());
    JHeader** el = (JHeader**)(arr + 1);
    for (size_t i = 0; i < v.arr.size(); i++) {
      JVal sub = jvmAnnoValToJVal(v.arr[i]);
      el[i] = sub.ty == JT_REF ? (JHeader*)sub.p() : (JHeader*)jvmBoxInt(sub.i());
    }
    return JVal::ofRef(arr);
  }
  default: return JVal::ofRef(nullptr);
  }
}

static std::string jvmAnnoProxyToString(void* obj) {
  JAnnoProxyFields* f = (JAnnoProxyFields*)((JHeader*)obj + 1);
  JClass* tc = (JClass*)(uintptr_t)f->typeCls;
  const JAnnotation* a = (const JAnnotation*)(uintptr_t)f->annoPtr;
  std::string s = "@" + dottedClassName(tc ? tc->name : "Annotation") + "(";
  if (a) {
    for (size_t i = 0; i < a->values.size(); i++) {
      if (i)
        s += ", ";
      s += a->values[i].first + "=";
      const JAnnoVal& v = a->values[i].second;
      if (v.tag == 's')
        s += v.str;
      else if (v.tag == 'I' || v.tag == 'B' || v.tag == 'S' || v.tag == 'C' || v.tag == 'J')
        s += std::to_string((long long)v.i64);
      else if (v.tag == 'Z')
        s += v.i64 ? "true" : "false";
      else if (v.tag == 'F')
        s += javaFloatToString(v.f32);
      else if (v.tag == 'D')
        s += javaDoubleToString(v.f64);
      else
        s += v.str;
    }
  }
  s += ")";
  return s;
}

static bool jvmInvokeAnnoProxy(void* obj, const char* name, const char* desc, JVal& out) {
  JAnnoProxyFields* f = (JAnnoProxyFields*)((JHeader*)obj + 1);
  JClass* tc = (JClass*)(uintptr_t)f->typeCls;
  const JAnnotation* a = (const JAnnotation*)(uintptr_t)f->annoPtr;
  std::string_view mn(name);
  if (mn == "annotationType")
    return out = JVal::ofRef(jvmClassObj(tc)), true;
  if (mn == "toString") {
    std::string s = jvmAnnoProxyToString(obj);
    return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
  }
  if (a) {
    for (const auto& kv : a->values)
      if (kv.first == mn)
        return out = jvmAnnoValToJVal(kv.second), true;
  }
  (void)desc;
  return false;
}

static JVal readRecordGetter(void* obj, const JRecordGetter& g) {
  if (g.kind == 1 && g.field) {
    uint8_t* a = (uint8_t*)obj + g.field->offset;
    if (g.field->ty == JT_INT)
      return JVal::ofInt(g.field->size == 1 ? (g.field->isSigned ? *(int8_t*)a : *(uint8_t*)a) : g.field->size == 2 ? (g.field->isSigned ? *(int16_t*)a : *(uint16_t*)a)
                                                                                                                    : *(int32_t*)a);
    if (g.field->ty == JT_FLOAT) {
      float fv = 0;
      memcpy(&fv, a, 4);
      return JVal::ofFloat(fv);
    }
    uint64_t raw = 0;
    memcpy(&raw, a, 8);
    return JVal{raw, g.field->ty};
  }
  if (g.method)
    return invokeMethod(*gRt, *g.method->owner, *g.method, {JVal::ofRef(obj)});
  return JVal::ofRef(nullptr);
}

static int32_t jvmRecordEquals(void* infoPtr, void* a, void* b) {
  if (a == b)
    return 1;
  if (!a || !b)
    return 0;
  JRecordBsmInfo* info = (JRecordBsmInfo*)infoPtr;
  if (((JHeader*)b)->cls != info->recordCls)
    return 0;
  for (const JRecordGetter& g : info->getters) {
    JVal va = readRecordGetter(a, g), vb = readRecordGetter(b, g);
    if (g.rawTy == 'F') {
      float fa = va.f(), fb = vb.f();
      if (std::isnan(fa) && std::isnan(fb))
        continue;
      if (va.u != vb.u)
        return 0;
    } else if (g.rawTy == 'D') {
      double da = va.d(), db = vb.d();
      if (std::isnan(da) && std::isnan(db))
        continue;
      if (va.u != vb.u)
        return 0;
    } else if (g.rawTy == 'L' || g.rawTy == '[') {
      if (va.p() == vb.p())
        continue;
      if (!va.p() || !vb.p() || !jvmObjectEquals(va.p(), vb.p()))
        return 0;
    } else if (va.u != vb.u)
      return 0;
  }
  return 1;
}

static int32_t jvmRecordHashCode(void* infoPtr, void* obj) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JRecordBsmInfo* info = (JRecordBsmInfo*)infoPtr;
  uint32_t h = 0;
  for (const JRecordGetter& g : info->getters) {
    JVal v = readRecordGetter(obj, g);
    uint32_t ch = 0;
    if (g.rawTy == 'Z')
      ch = v.i() ? 1231u : 1237u;
    else if (g.rawTy == 'J')
      ch = (uint32_t)(v.u ^ (v.u >> 32));
    else if (g.rawTy == 'F') {
      float fv = v.f();
      ch = std::isnan(fv) ? 0x7fc00000u : (uint32_t)v.u;
    } else if (g.rawTy == 'D') {
      double dv = v.d();
      uint64_t b = std::isnan(dv) ? 0x7ff8000000000000ULL : v.u;
      ch = (uint32_t)(b ^ (b >> 32));
    } else if (g.rawTy == 'L' || g.rawTy == '[')
      ch = v.p() ? (uint32_t)jvmObjectHashCode(v.p()) : 0u;
    else
      ch = (uint32_t)v.i();
    h = h * 31u + ch;
  }
  return (int32_t)h;
}

static void* jvmRecordToString(void* infoPtr, void* obj) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JRecordBsmInfo* info = (JRecordBsmInfo*)infoPtr;
  std::string s = info->recordCls ? info->recordCls->name : "Record";
  size_t sl = s.find_last_of("/$");
  if (sl != std::string::npos)
    s = s.substr(sl + 1);
  s.push_back('[');
  for (size_t i = 0; i < info->getters.size(); i++) {
    if (i)
      s += ", ";
    s += (i < info->names.size() ? info->names[i] : ("f" + std::to_string(i))) + "=";
    const JRecordGetter& g = info->getters[i];
    JVal v = readRecordGetter(obj, g);
    if (g.rawTy == 'Z')
      s += v.i() ? "true" : "false";
    else if (g.rawTy == 'C')
      s.push_back((char)v.i());
    else if (g.rawTy == 'I' || g.rawTy == 'B' || g.rawTy == 'S')
      s += std::to_string(v.i());
    else if (g.rawTy == 'J')
      s += std::to_string((long long)v.l());
    else if (g.rawTy == 'F')
      s += javaFloatToString(v.f());
    else if (g.rawTy == 'D')
      s += javaDoubleToString(v.d());
    else
      s += objectToStdString(v.p());
  }
  s.push_back(']');
  return jvmNewString(s.data(), s.size());
}

static int32_t jvmSwitchDispatch(void* infoPtr, void* selector, int32_t restartIdx) {
  if (!selector)
    return -1;
  JSwitchBsmInfo* info = (JSwitchBsmInfo*)infoPtr;
  if (restartIdx < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "negative restartIndex");
  JHeader* sh = (JHeader*)selector;
  for (size_t i = (size_t)restartIdx; i < info->labels.size(); i++) {
    const JSwitchLabel& lbl = info->labels[i];
    if (lbl.kind == 0) {
      if (lbl.cls && gRt->isAssignableFrom(lbl.cls, sh->cls))
        return (int32_t)i;
    } else if (lbl.kind == 1) {
      if (info->isEnumSwitch) {
        if (sh->cls && gRt->isAssignableFrom(gRt->clsEnum, sh->cls)) {
          JHeader* nm = nullptr;
          memcpy(&nm, (uint8_t*)sh + gRt->clsEnum->fields[0].offset, sizeof(nm));
          if (nm && isJString(nm) && (size_t)nm->len == lbl.str.size() && memcmp(jstrData(nm), lbl.str.data(), lbl.str.size()) == 0)
            return (int32_t)i;
        }
      } else if (isJString(sh) && (size_t)sh->len == lbl.str.size() && memcmp(jstrData(sh), lbl.str.data(), lbl.str.size()) == 0)
        return (int32_t)i;
    } else if (lbl.kind == 2) {
      if (sh->cls == gRt->clsInteger && jvmUnboxInt(sh) == lbl.iVal)
        return (int32_t)i;
      if (sh->cls == gRt->clsByte && jvmUnboxByte(sh) == lbl.iVal)
        return (int32_t)i;
      if (sh->cls == gRt->clsShort && jvmUnboxShort(sh) == lbl.iVal)
        return (int32_t)i;
      if (sh->cls == gRt->clsCharacter && jvmUnboxChar(sh) == lbl.iVal)
        return (int32_t)i;
    }
  }
  return (int32_t)info->labels.size();
}

// --- Core Reflection: java/lang/Class, Method, Field, Constructor ---

struct JReflectFields {
  int64_t owner;
  int64_t ptr;
  uint8_t accessible;
};
static_assert(offsetof(JReflectFields, ptr) == 8 && offsetof(JReflectFields, accessible) == 16, "JReflectFields");

static JClass* classObjTarget(void* clsObj) {
  if (!clsObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JClassObjBody*)((JHeader*)clsObj + 1))->target;
}

static JClass* descriptorToClass(JvmRuntime& rt, const std::string& desc, size_t& pos) {
  if (pos >= desc.size())
    return rt.clsPrimVoid;
  char c = desc[pos++];
  switch (c) {
  case 'I': return rt.clsPrimInt;
  case 'J': return rt.clsPrimLong;
  case 'D': return rt.clsPrimDouble;
  case 'F': return rt.clsPrimFloat;
  case 'Z': return rt.clsPrimBool;
  case 'C': return rt.clsPrimChar;
  case 'B': return rt.clsPrimByte;
  case 'S': return rt.clsPrimShort;
  case 'V': return rt.clsPrimVoid;
  case 'L': {
    size_t semi = desc.find(';', pos);
    if (semi == std::string::npos)
      return rt.clsObject;
    std::string nm = desc.substr(pos, semi - pos);
    pos = semi + 1;
    JClass* r = rt.resolveClass(nm);
    return r ? r : rt.clsObject;
  }
  case '[': {
    size_t start = pos - 1;
    while (pos < desc.size() && desc[pos] == '[')
      pos++;
    if (pos < desc.size() && desc[pos] == 'L') {
      size_t semi = desc.find(';', pos);
      pos = semi == std::string::npos ? desc.size() : semi + 1;
    } else if (pos < desc.size())
      pos++;
    return rt.resolveArrayClass(desc.substr(start, pos - start));
  }
  default: return rt.clsObject;
  }
}

static JHeader* makeReflectMethod(JClass* owner, JMethod* m) {
  JHeader* h = jvmNewObjRaw(gRt->clsReflectMethod);
  JReflectFields* f = (JReflectFields*)(h + 1);
  f->owner = (int64_t)(uintptr_t)owner;
  f->ptr = (int64_t)(uintptr_t)m;
  f->accessible = 0;
  return h;
}
static JHeader* makeReflectField(JClass* owner, JField* fld) {
  JHeader* h = jvmNewObjRaw(gRt->clsReflectField);
  JReflectFields* f = (JReflectFields*)(h + 1);
  f->owner = (int64_t)(uintptr_t)owner;
  f->ptr = (int64_t)(uintptr_t)fld;
  f->accessible = 0;
  return h;
}
static JHeader* makeReflectCtor(JClass* owner, JMethod* m) {
  JHeader* h = jvmNewObjRaw(gRt->clsReflectCtor);
  JReflectFields* f = (JReflectFields*)(h + 1);
  f->owner = (int64_t)(uintptr_t)owner;
  f->ptr = (int64_t)(uintptr_t)m;
  f->accessible = 0;
  return h;
}

static bool methodParamsMatch(JvmRuntime& rt, const JMethod& m, JHeader* paramTypesArr) {
  int32_t nWant = paramTypesArr ? paramTypesArr->len : 0;
  if ((size_t)nWant != m.params.size())
    return false;
  if (nWant == 0)
    return true;
  JHeader** want = (JHeader**)(paramTypesArr + 1);
  size_t pos = 1;
  for (int32_t i = 0; i < nWant; i++) {
    JClass* actual = descriptorToClass(rt, m.desc, pos);
    JClass* expected = want[i] ? classObjTarget(want[i]) : nullptr;
    if (actual != expected)
      return false;
  }
  return true;
}

static JVal unboxForChar(void* obj, char raw) {
  if (raw == 'I')
    return JVal::ofInt(jvmUnboxInt(obj));
  if (raw == 'J')
    return JVal::ofLong(jvmUnboxLong(obj));
  if (raw == 'D')
    return JVal::ofDouble(jvmUnboxDouble(obj));
  if (raw == 'F')
    return JVal::ofFloat(jvmUnboxFloat(obj));
  if (raw == 'Z')
    return JVal::ofInt(jvmUnboxBool(obj));
  if (raw == 'C')
    return JVal::ofInt(jvmUnboxChar(obj));
  if (raw == 'B')
    return JVal::ofInt(jvmUnboxByte(obj));
  if (raw == 'S')
    return JVal::ofInt(jvmUnboxShort(obj));
  return JVal::ofRef(obj);
}

static void* boxForDesc(const JVal& v, const std::string& desc) {
  if (desc.empty() || desc[0] == 'V')
    return nullptr;
  char c = desc[0];
  if (c == 'I')
    return jvmBoxInt(v.i());
  if (c == 'J')
    return jvmBoxLong(v.l());
  if (c == 'D')
    return jvmBoxDouble(v.d());
  if (c == 'F')
    return jvmBoxFloat(v.f());
  if (c == 'Z')
    return jvmBoxBool(v.i());
  if (c == 'C')
    return jvmBoxChar(v.i());
  if (c == 'B')
    return jvmBoxByte(v.i());
  if (c == 'S')
    return jvmBoxShort(v.i());
  return v.p();
}

static void* jvmClassForName(void* nameObj) {
  if (!nameObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string s(jstrData((JHeader*)nameObj), (size_t)((JHeader*)nameObj)->len);
  for (char& ch : s)
    if (ch == '.')
      ch = '/';
  JClass* c = gRt->resolveClass(s);
  if (!c)
    jvmThrowNew("java/lang/ClassNotFoundException", s);
  jvmEnsureClinit(*gRt, c);
  return jvmClassObj(c);
}

static void* jvmReflectMethodInvoke(void* mObj, void* recv, void* argsArrObj) {
  if (!mObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JReflectFields* rf = (JReflectFields*)((JHeader*)mObj + 1);
  JClass* owner = (JClass*)(uintptr_t)rf->owner;
  JMethod* m = (JMethod*)(uintptr_t)rf->ptr;
  JHeader* argsArr = (JHeader*)argsArrObj;
  int32_t nargs = argsArr ? argsArr->len : 0;
  if ((size_t)nargs != m->params.size())
    jvmThrowNew("java/lang/IllegalArgumentException", "wrong number of arguments");
  if (!m->isStatic && !recv)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (m->isStatic)
    jvmEnsureClinit(*gRt, owner);

  std::vector<JVal> callArgs;
  if (!m->isStatic)
    callArgs.push_back(JVal::ofRef(recv));
  JHeader** rawArgs = argsArr ? (JHeader**)(argsArr + 1) : nullptr;
  for (int32_t i = 0; i < nargs; i++)
    callArgs.push_back(unboxForChar(rawArgs[i], i < (int32_t)m->paramRaw.size() ? m->paramRaw[(size_t)i] : 'L'));

  JMethod* target = m;
  if (!m->isStatic && !m->isPrivate && recv) {
    JClass* dc = ((JHeader*)recv)->cls;
    if (JMethod* vm = gRt->findVirtualMethod(dc, m->name, m->desc))
      target = vm;
  }
  JVal res = invokeMethod(*gRt, *target->owner, *target, callArgs);
  size_t rp = m->desc.find(')');
  std::string retDesc = rp != std::string::npos ? m->desc.substr(rp + 1) : "V";
  return boxForDesc(res, retDesc);
}

static void* jvmReflectCtorNewInstance(void* cObj, void* argsArrObj) {
  if (!cObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JReflectFields* rf = (JReflectFields*)((JHeader*)cObj + 1);
  JClass* owner = (JClass*)(uintptr_t)rf->owner;
  JMethod* m = (JMethod*)(uintptr_t)rf->ptr;
  JHeader* argsArr = (JHeader*)argsArrObj;
  int32_t nargs = argsArr ? argsArr->len : 0;
  if ((size_t)nargs != m->params.size())
    jvmThrowNew("java/lang/IllegalArgumentException", "wrong number of arguments");
  jvmEnsureClinit(*gRt, owner);
  JHeader* inst = jvmNewObjRaw(owner);
  std::vector<JVal> callArgs;
  callArgs.push_back(JVal::ofRef(inst));
  JHeader** rawArgs = argsArr ? (JHeader**)(argsArr + 1) : nullptr;
  for (int32_t i = 0; i < nargs; i++)
    callArgs.push_back(unboxForChar(rawArgs[i], i < (int32_t)m->paramRaw.size() ? m->paramRaw[(size_t)i] : 'L'));
  invokeMethod(*gRt, *owner, *m, callArgs);
  return inst;
}

static uint8_t* reflectFieldAddr(void* fObj, void* obj, JField*& fldOut) {
  if (!fObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JReflectFields* rf = (JReflectFields*)((JHeader*)fObj + 1);
  JClass* owner = (JClass*)(uintptr_t)rf->owner;
  JField* fld = (JField*)(uintptr_t)rf->ptr;
  fldOut = fld;
  if (fld->isStatic) {
    jvmEnsureClinit(*gRt, owner);
    return (uint8_t*)&owner->statics[fld->offset];
  }
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (uint8_t*)obj + fld->offset;
}

static void* jvmReflectFieldGet(void* fObj, void* obj) {
  JField* fld = nullptr;
  uint8_t* addr = reflectFieldAddr(fObj, obj, fld);
  if (fld->isStatic) {
    uint64_t raw = 0;
    memcpy(&raw, addr, 8);
    return boxForDesc(JVal{raw, fld->ty}, fld->desc);
  }
  if (fld->ty == JT_INT) {
    int32_t v = fld->size == 1 ? (fld->isSigned ? *(int8_t*)addr : *(uint8_t*)addr) : fld->size == 2 ? (fld->isSigned ? *(int16_t*)addr : *(uint16_t*)addr)
                                                                                                     : *(int32_t*)addr;
    return boxForDesc(JVal::ofInt(v), fld->desc);
  }
  if (fld->ty == JT_FLOAT) {
    float v = 0;
    memcpy(&v, addr, 4);
    return jvmBoxFloat(v);
  }
  uint64_t raw = 0;
  memcpy(&raw, addr, 8);
  return boxForDesc(JVal{raw, fld->ty}, fld->desc);
}

static void jvmReflectFieldSet(void* fObj, void* obj, void* valObj) {
  JField* fld = nullptr;
  uint8_t* addr = reflectFieldAddr(fObj, obj, fld);
  char c = fld->desc.empty() ? 'L' : fld->desc[0];
  JVal v = unboxForChar(valObj, c);
  if (fld->isStatic) {
    memcpy(addr, &v.u, 8);
  } else if (fld->size == 1) {
    *(uint8_t*)addr = (uint8_t)v.u;
  } else if (fld->size == 2) {
    *(uint16_t*)addr = (uint16_t)v.u;
  } else if (fld->size == 4) {
    uint32_t w = (uint32_t)v.u;
    memcpy(addr, &w, 4);
  } else {
    memcpy(addr, &v.u, 8);
  }
}

static int32_t jvmReflectFieldGetInt(void* fObj, void* obj) {
  JField* fld = nullptr;
  uint8_t* addr = reflectFieldAddr(fObj, obj, fld);
  if (fld->isStatic) {
    uint64_t raw = 0;
    memcpy(&raw, addr, 8);
    return (int32_t)raw;
  }
  if (fld->size == 1)
    return fld->isSigned ? *(int8_t*)addr : *(uint8_t*)addr;
  if (fld->size == 2)
    return fld->isSigned ? *(int16_t*)addr : *(uint16_t*)addr;
  int32_t v = 0;
  memcpy(&v, addr, 4);
  return v;
}

static void jvmReflectFieldSetInt(void* fObj, void* obj, int32_t val) {
  JField* fld = nullptr;
  uint8_t* addr = reflectFieldAddr(fObj, obj, fld);
  if (fld->isStatic) {
    uint64_t raw = (uint64_t)(int64_t)val;
    memcpy(addr, &raw, 8);
  } else if (fld->size == 1)
    *(uint8_t*)addr = (uint8_t)val;
  else if (fld->size == 2)
    *(uint16_t*)addr = (uint16_t)val;
  else
    memcpy(addr, &val, 4);
}

static double jvmReflectFieldGetDouble(void* fObj, void* obj) {
  JField* fld = nullptr;
  uint8_t* addr = reflectFieldAddr(fObj, obj, fld);
  double v = 0;
  if (fld->ty == JT_DOUBLE)
    memcpy(&v, addr, 8);
  else if (fld->ty == JT_FLOAT) {
    float fv = 0;
    memcpy(&fv, addr, 4);
    v = fv;
  } else if (fld->ty == JT_LONG) {
    int64_t lv = 0;
    memcpy(&lv, addr, 8);
    v = (double)lv;
  } else
    v = (double)jvmReflectFieldGetInt(fObj, obj);
  return v;
}

static void jvmReflectFieldSetDouble(void* fObj, void* obj, double val) {
  JField* fld = nullptr;
  uint8_t* addr = reflectFieldAddr(fObj, obj, fld);
  memcpy(addr, &val, 8);
}

static void* jvmLhmPut(void* m, void* k, void* v);
static void* jvmLhmGet(void* m, void* k);
static void* jvmLhmGetOrDefault(void* m, void* k, void* def);
static int32_t jvmLhmContainsKey(void* m, void* k);
static void* jvmLhmRemove(void* m, void* k);
static int32_t jvmLhmSize(void* m);
static void jvmLhmClear(void* m);
static void* jvmLhmExtractList(void* m, bool takeVals);
static int32_t jvmLhsAdd(void* s, void* e);
static int32_t jvmLhsContains(void* s, void* e);
static int32_t jvmLhsRemove(void* s, void* e);
static int32_t jvmLhsSize(void* s);
static void jvmLhsClear(void* s);
static void* jvmLhsIterator(void* s);
static int32_t jvmTsAdd(void* s, void* e);
static int32_t jvmTsContains(void* s, void* e);
static int32_t jvmTsRemove(void* s, void* e);
static int32_t jvmTsSize(void* s);
static void jvmTsClear(void* s);
static void* jvmTsIterator(void* s);
static void* jvmChmPut(void* m, void* k, void* v);
static void* jvmChmGet(void* m, void* k);
static void* jvmChmGetOrDefault(void* m, void* k, void* def);
static int32_t jvmChmContainsKey(void* m, void* k);
static void* jvmChmRemove(void* m, void* k);
static int32_t jvmChmSize(void* m);
static void jvmChmClear(void* m);
static void* jvmChmKeySet(void* m);
static void* jvmChmValues(void* m);
static int32_t jvmBqSize(void* q);
static int32_t jvmBqOffer(void* q, void* e);
static int32_t jvmBqContains(void* q, void* e);
static void jvmBqClear(void* q);
static void* jvmBqIterator(void* q);
static int32_t jvmGzipReadByte(void* s);
static int32_t jvmGzipReadBuf(void* s, uint8_t* dst, int32_t len);
static void jvmGzipWriteBytes(void* s, const uint8_t* data, size_t len);
static void jvmGzipFinish(void* s);

// --- java/io/* (File, Streams, Readers, Writers) ---

struct JByteArrInFields {
  JHeader* buf;
  int32_t pos;
  int32_t count;
};
struct JByteArrOutFields {
  JHeader* buf;
  int32_t count;
};
struct JPrintWriterFields {
  JHeader* out;
  int64_t fp;
  uint8_t ownsFp;
};
static_assert(offsetof(JByteArrInFields, pos) == 8 && offsetof(JByteArrInFields, count) == 12, "JByteArrInFields");
static_assert(offsetof(JPrintWriterFields, fp) == 8 && offsetof(JPrintWriterFields, ownsFp) == 16, "JPrintWriterFields");

static std::string jstrToStd(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  return std::string(jstrData(h), (size_t)h->len);
}

static std::string fileObjPath(void* fObj) {
  if (!fObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* p = nullptr;
  memcpy(&p, (JHeader*)fObj + 1, sizeof(p));
  return p ? jstrToStd(p) : "";
}

static FILE*& fpField(void* obj) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  return *(FILE**)((JHeader*)obj + 1);
}

static int32_t jvmStreamReadByte(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if (h->cls == gRt->clsFileInputStream) {
    FILE* fp = fpField(s);
    if (!fp)
      jvmThrowNew("java/io/IOException", "Stream closed");
    int c = fgetc(fp);
    return c == EOF ? -1 : c;
  }
  if (h->cls == gRt->clsByteArrayInputStream) {
    JByteArrInFields* b = (JByteArrInFields*)(h + 1);
    if (!b->buf || b->pos >= b->count)
      return -1;
    return ((const uint8_t*)(b->buf + 1))[b->pos++];
  }
  if (h->cls == gRt->clsGZIPInputStream)
    return jvmGzipReadByte(s);
  return -1;
}

static int32_t jvmStreamReadBuf(void* s, void* arrObj, int32_t off, int32_t len) {
  if (!s || !arrObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* arr = (JHeader*)arrObj;
  if (off < 0 || len < 0 || off + len > arr->len)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", "read");
  if (len == 0)
    return 0;
  JHeader* h = (JHeader*)s;
  uint8_t* dst = (uint8_t*)(arr + 1) + off;
  if (h->cls == gRt->clsFileInputStream) {
    FILE* fp = fpField(s);
    if (!fp)
      jvmThrowNew("java/io/IOException", "Stream closed");
    size_t got = fread(dst, 1, (size_t)len, fp);
    return got == 0 ? -1 : (int32_t)got;
  }
  if (h->cls == gRt->clsByteArrayInputStream) {
    JByteArrInFields* b = (JByteArrInFields*)(h + 1);
    if (!b->buf || b->pos >= b->count)
      return -1;
    int32_t avail = b->count - b->pos;
    int32_t n = std::min(len, avail);
    memcpy(dst, (const uint8_t*)(b->buf + 1) + b->pos, (size_t)n);
    b->pos += n;
    return n;
  }
  if (h->cls == gRt->clsGZIPInputStream)
    return jvmGzipReadBuf(s, dst, len);
  return -1;
}

static void jvmBaosEnsure(void* baos, int32_t extra) {
  JByteArrOutFields* b = (JByteArrOutFields*)((JHeader*)baos + 1);
  int32_t need = b->count + extra;
  int32_t cap = b->buf ? b->buf->len : 0;
  if (need <= cap)
    return;
  int32_t newCap = std::max(std::max(cap * 2, 32), need);
  JHeader* nb = (JHeader*)jvmNewArray(8, newCap);
  if (b->buf && b->count > 0)
    memcpy(nb + 1, b->buf + 1, (size_t)b->count);
  b->buf = nb;
}

static void jvmStreamWriteBytes(void* s, const uint8_t* data, size_t len) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if (h->cls == gRt->clsFileOutputStream || h->cls == gRt->clsFileWriter) {
    FILE* fp = fpField(s);
    if (!fp)
      jvmThrowNew("java/io/IOException", "Stream closed");
    if (len)
      fwrite(data, 1, len, fp);
    return;
  }
  if (h->cls == gRt->clsByteArrayOutputStream) {
    if (len) {
      jvmBaosEnsure(s, (int32_t)len);
      JByteArrOutFields* b = (JByteArrOutFields*)(h + 1);
      memcpy((uint8_t*)(b->buf + 1) + b->count, data, len);
      b->count += (int32_t)len;
    }
    return;
  }
  if (h->cls == gRt->clsPrintStream) {
    if (len)
      fwrite(data, 1, len, psStream(s));
    return;
  }
  if (h->cls == gRt->clsGZIPOutputStream) {
    jvmGzipWriteBytes(s, data, len);
    return;
  }
  if (h->cls == gRt->clsPrintWriter) {
    JPrintWriterFields* pw = (JPrintWriterFields*)(h + 1);
    if (pw->fp) {
      if (len)
        fwrite(data, 1, len, (FILE*)(uintptr_t)pw->fp);
    } else if (pw->out) {
      jvmStreamWriteBytes(pw->out, data, len);
    }
    return;
  }
}

static void jvmStreamFlush(void* s) {
  if (!s)
    return;
  JHeader* h = (JHeader*)s;
  if (h->cls == gRt->clsFileOutputStream || h->cls == gRt->clsFileWriter) {
    if (FILE* fp = fpField(s))
      fflush(fp);
  } else if (h->cls == gRt->clsPrintStream) {
    fflush(psStream(s));
  } else if (h->cls == gRt->clsPrintWriter) {
    JPrintWriterFields* pw = (JPrintWriterFields*)(h + 1);
    if (pw->fp)
      fflush((FILE*)(uintptr_t)pw->fp);
    else if (pw->out)
      jvmStreamFlush(pw->out);
  }
}

static void jvmStreamClose(void* s) {
  if (!s)
    return;
  JHeader* h = (JHeader*)s;
  if (h->cls == gRt->clsFileInputStream || h->cls == gRt->clsFileOutputStream || h->cls == gRt->clsFileWriter) {
    FILE*& fp = fpField(s);
    if (fp && fp != stdin && fp != stdout && fp != stderr)
      fclose(fp);
    fp = nullptr;
  } else if (h->cls == gRt->clsInputStreamReader || h->cls == gRt->clsFileReader) {
    JHeader* in = nullptr;
    memcpy(&in, h + 1, sizeof(in));
    if (in)
      jvmStreamClose(in);
  } else if (h->cls == gRt->clsBufferedReader) {
    JHeader* in = nullptr;
    memcpy(&in, h + 1, sizeof(in));
    if (in)
      jvmStreamClose(in);
  } else if (h->cls == gRt->clsGZIPOutputStream) {
    jvmGzipFinish(s);
    JHeader* outS = nullptr;
    memcpy(&outS, (uint8_t*)(h + 1) + 8, sizeof(outS));
    if (outS)
      jvmStreamClose(outS);
  } else if (h->cls == gRt->clsGZIPInputStream) {
    JHeader* inS = nullptr;
    memcpy(&inS, (uint8_t*)(h + 1) + 8, sizeof(inS));
    if (inS)
      jvmStreamClose(inS);
  } else if (h->cls == gRt->clsPrintWriter) {
    JPrintWriterFields* pw = (JPrintWriterFields*)(h + 1);
    if (pw->fp) {
      FILE* f = (FILE*)(uintptr_t)pw->fp;
      if (pw->ownsFp && f != stdout && f != stderr)
        fclose(f);
      else
        fflush(f);
      pw->fp = 0;
    } else if (pw->out) {
      jvmStreamClose(pw->out);
    }
  }
}

static int32_t jvmReaderReadChar(void* r) {
  if (!r)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)r;
  if (h->cls == gRt->clsInputStreamReader || h->cls == gRt->clsFileReader) {
    JHeader* in = nullptr;
    memcpy(&in, h + 1, sizeof(in));
    return in ? jvmStreamReadByte(in) : -1;
  }
  if (h->cls == gRt->clsBufferedReader) {
    JHeader* in = nullptr;
    memcpy(&in, h + 1, sizeof(in));
    return in ? jvmReaderReadChar(in) : -1;
  }
  return -1;
}

static void* jvmBufferedReaderReadLine(void* br) {
  if (!br)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string line;
  bool any = false;
  while (true) {
    int32_t c = jvmReaderReadChar(br);
    if (c < 0)
      break;
    any = true;
    if (c == '\n')
      break;
    if (c == '\r') {
      // Peek next char if FILE-backed, or consume \n if present.
      JHeader* in = nullptr;
      memcpy(&in, (JHeader*)br + 1, sizeof(in));
      if (in && (in->cls == gRt->clsInputStreamReader || in->cls == gRt->clsFileReader)) {
        JHeader* strm = nullptr;
        memcpy(&strm, in + 1, sizeof(strm));
        if (strm && strm->cls == gRt->clsFileInputStream && fpField(strm)) {
          int nxt = fgetc(fpField(strm));
          if (nxt != '\n' && nxt != EOF)
            ungetc(nxt, fpField(strm));
        } else if (strm && strm->cls == gRt->clsByteArrayInputStream) {
          JByteArrInFields* b = (JByteArrInFields*)(strm + 1);
          if (b->buf && b->pos < b->count && ((const uint8_t*)(b->buf + 1))[b->pos] == '\n')
            b->pos++;
        }
      }
      break;
    }
    line.push_back((char)c);
  }
  if (!any)
    return nullptr;
  return jvmNewString(line.data(), line.size());
}

// --- Object Comparison (Comparable / Comparator) ---

static int32_t jvmCompareObjects(void* a, void* b, void* comparator = nullptr) {
  if (comparator) {
    uint64_t args[3] = {(uint64_t)(uintptr_t)comparator, (uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b};
    return (int32_t)jvmInvokeVirtualRaw(comparator, "compare", "(Ljava/lang/Object;Ljava/lang/Object;)I", args, 3);
  }
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (a == b)
    return 0;
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  if (isJString(ha) && isJString(hb))
    return jvmStrCompareTo(a, b);
  if (ha->cls == gRt->clsInteger && hb->cls == gRt->clsInteger) {
    int32_t va = jvmUnboxInt(a), vb = jvmUnboxInt(b);
    return va < vb ? -1 : (va > vb ? 1 : 0);
  }
  if (ha->cls == gRt->clsLong && hb->cls == gRt->clsLong) {
    int64_t va = jvmUnboxLong(a), vb = jvmUnboxLong(b);
    return va < vb ? -1 : (va > vb ? 1 : 0);
  }
  if (ha->cls == gRt->clsDouble && hb->cls == gRt->clsDouble) {
    double va = jvmUnboxDouble(a), vb = jvmUnboxDouble(b);
    if (std::isnan(va))
      return std::isnan(vb) ? 0 : 1;
    if (std::isnan(vb))
      return -1;
    return va < vb ? -1 : (va > vb ? 1 : 0);
  }
  if (ha->cls == gRt->clsFloat && hb->cls == gRt->clsFloat) {
    float va = jvmUnboxFloat(a), vb = jvmUnboxFloat(b);
    if (std::isnan(va))
      return std::isnan(vb) ? 0 : 1;
    if (std::isnan(vb))
      return -1;
    return va < vb ? -1 : (va > vb ? 1 : 0);
  }
  if (ha->cls == gRt->clsCharacter && hb->cls == gRt->clsCharacter)
    return jvmUnboxChar(a) - jvmUnboxChar(b);
  if (ha->cls == gRt->clsBoolean && hb->cls == gRt->clsBoolean)
    return jvmUnboxBool(a) - jvmUnboxBool(b);
  if (ha->cls == gRt->clsBigInteger && hb->cls == gRt->clsBigInteger)
    return jvmBigIntCompareTo(a, b);
  if (ha->cls == gRt->clsBigDecimal && hb->cls == gRt->clsBigDecimal)
    return jvmBigDecCompareTo(a, b);
  if ((ha->cls == gRt->clsInstant && hb->cls == gRt->clsInstant) ||
      (ha->cls == gRt->clsDuration && hb->cls == gRt->clsDuration)) {
    int64_t sa = *(int64_t*)(ha + 1), sb = *(int64_t*)(hb + 1);
    if (sa != sb)
      return sa < sb ? -1 : 1;
    int32_t na = *(int32_t*)((uint8_t*)(ha + 1) + 8), nb = *(int32_t*)((uint8_t*)(hb + 1) + 8);
    return na < nb ? -1 : (na > nb ? 1 : 0);
  }
  if (ha->cls == gRt->clsLocalDate && hb->cls == gRt->clsLocalDate) {
    int32_t *fa = (int32_t*)(ha + 1), *fb = (int32_t*)(hb + 1);
    for (int i = 0; i < 3; i++)
      if (fa[i] != fb[i])
        return fa[i] < fb[i] ? -1 : 1;
    return 0;
  }
  if (ha->cls == gRt->clsLocalTime && hb->cls == gRt->clsLocalTime) {
    int32_t *fa = (int32_t*)(ha + 1), *fb = (int32_t*)(hb + 1);
    for (int i = 0; i < 4; i++)
      if (fa[i] != fb[i])
        return fa[i] < fb[i] ? -1 : 1;
    return 0;
  }
  if (ha->cls == gRt->clsLocalDateTime && hb->cls == gRt->clsLocalDateTime) {
    int32_t *fa = (int32_t*)(ha + 1), *fb = (int32_t*)(hb + 1);
    for (int i = 0; i < 7; i++)
      if (fa[i] != fb[i])
        return fa[i] < fb[i] ? -1 : 1;
    return 0;
  }
  if (ha->cls == gRt->clsPath && hb->cls == gRt->clsPath) {
    std::string sa = pathObjStr(a), sb = pathObjStr(b);
    return sa < sb ? -1 : (sa > sb ? 1 : 0);
  }
  if (gRt->isAssignableFrom(gRt->clsEnum, ha->cls) && ha->cls == hb->cls)
    return jvmEnumCompareTo(a, b);
  if (!ha->cls->isBuiltin) {
    uint64_t args[2] = {(uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b};
    return (int32_t)jvmInvokeVirtualRaw(a, "compareTo", "(Ljava/lang/Object;)I", args, 2);
  }
  jvmThrowNew("java/lang/ClassCastException", (ha->cls ? ha->cls->name : "Object") + " is not Comparable");
  return 0;
}

// --- java/util/LinkedList & java/util/ArrayDeque ---

struct JDequeFields {
  JHeader* data;
  int32_t head;
  int32_t size;
};
static_assert(offsetof(JDequeFields, head) == 8 && offsetof(JDequeFields, size) == 12, "JDequeFields");

static JDequeFields* dqBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JDequeFields*)((JHeader*)p + 1);
}

static void jvmDqInit(void* dq, int32_t cap) {
  JDequeFields* b = dqBody(dq);
  int32_t p2 = 16;
  while (p2 < cap && p2 < (1 << 28))
    p2 <<= 1;
  b->data = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), p2);
  b->head = 0;
  b->size = 0;
}

static void jvmDqEnsure(void* dq, int32_t need) {
  JDequeFields* b = dqBody(dq);
  if (!b->data) {
    jvmDqInit(dq, std::max(need, 16));
    return;
  }
  int32_t cap = b->data->len;
  if (need <= cap)
    return;
  int32_t newCap = cap * 2;
  while (newCap < need)
    newCap *= 2;
  JHeader* na = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), newCap);
  void** dst = (void**)(na + 1);
  void** src = (void**)(b->data + 1);
  int32_t mask = cap - 1;
  for (int32_t i = 0; i < b->size; i++)
    dst[i] = src[(b->head + i) & mask];
  b->data = na;
  b->head = 0;
}

static void jvmDqAddLast(void* dq, void* e) {
  JDequeFields* b = dqBody(dq);
  jvmDqEnsure(dq, b->size + 1);
  int32_t mask = b->data->len - 1;
  ((void**)(b->data + 1))[(b->head + b->size) & mask] = e;
  b->size++;
}

static void jvmDqAddFirst(void* dq, void* e) {
  JDequeFields* b = dqBody(dq);
  jvmDqEnsure(dq, b->size + 1);
  int32_t mask = b->data->len - 1;
  b->head = (b->head - 1) & mask;
  ((void**)(b->data + 1))[b->head] = e;
  b->size++;
}

static void* jvmDqPollFirst(void* dq) {
  JDequeFields* b = dqBody(dq);
  if (b->size == 0 || !b->data)
    return nullptr;
  int32_t mask = b->data->len - 1;
  void** el = (void**)(b->data + 1);
  void* res = el[b->head];
  el[b->head] = nullptr;
  b->head = (b->head + 1) & mask;
  b->size--;
  return res;
}

static void* jvmDqPollLast(void* dq) {
  JDequeFields* b = dqBody(dq);
  if (b->size == 0 || !b->data)
    return nullptr;
  int32_t mask = b->data->len - 1;
  int32_t idx = (b->head + b->size - 1) & mask;
  void** el = (void**)(b->data + 1);
  void* res = el[idx];
  el[idx] = nullptr;
  b->size--;
  return res;
}

static void* jvmDqRemoveFirst(void* dq) {
  if (dqBody(dq)->size == 0)
    jvmThrowNew("java/util/NoSuchElementException", "");
  return jvmDqPollFirst(dq);
}

static void* jvmDqRemoveLast(void* dq) {
  if (dqBody(dq)->size == 0)
    jvmThrowNew("java/util/NoSuchElementException", "");
  return jvmDqPollLast(dq);
}

static void* jvmDqPeekFirst(void* dq) {
  JDequeFields* b = dqBody(dq);
  return b->size == 0 || !b->data ? nullptr : ((void**)(b->data + 1))[b->head];
}

static void* jvmDqPeekLast(void* dq) {
  JDequeFields* b = dqBody(dq);
  return b->size == 0 || !b->data ? nullptr : ((void**)(b->data + 1))[(b->head + b->size - 1) & (b->data->len - 1)];
}

static void* jvmDqGet(void* dq, int32_t idx) {
  JDequeFields* b = dqBody(dq);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  return ((void**)(b->data + 1))[(b->head + idx) & (b->data->len - 1)];
}

static void* jvmDqSet(void* dq, int32_t idx, void* val) {
  JDequeFields* b = dqBody(dq);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  int32_t slot = (b->head + idx) & (b->data->len - 1);
  void** el = (void**)(b->data + 1);
  void* old = el[slot];
  el[slot] = val;
  return old;
}

static void jvmDqAddAt(void* dq, int32_t idx, void* val) {
  JDequeFields* b = dqBody(dq);
  if (idx < 0 || idx > b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  if (idx == 0)
    return jvmDqAddFirst(dq, val);
  if (idx == b->size)
    return jvmDqAddLast(dq, val);
  jvmDqEnsure(dq, b->size + 1);
  int32_t mask = b->data->len - 1;
  void** el = (void**)(b->data + 1);
  for (int32_t i = b->size; i > idx; i--)
    el[(b->head + i) & mask] = el[(b->head + i - 1) & mask];
  el[(b->head + idx) & mask] = val;
  b->size++;
}

static void* jvmDqRemoveAt(void* dq, int32_t idx) {
  JDequeFields* b = dqBody(dq);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  if (idx == 0)
    return jvmDqPollFirst(dq);
  if (idx == b->size - 1)
    return jvmDqPollLast(dq);
  int32_t mask = b->data->len - 1;
  void** el = (void**)(b->data + 1);
  void* old = el[(b->head + idx) & mask];
  for (int32_t i = idx; i + 1 < b->size; i++)
    el[(b->head + i) & mask] = el[(b->head + i + 1) & mask];
  el[(b->head + b->size - 1) & mask] = nullptr;
  b->size--;
  return old;
}

static int32_t jvmDqIndexOf(void* dq, void* elem) {
  JDequeFields* b = dqBody(dq);
  if (!b->data || b->size == 0)
    return -1;
  int32_t mask = b->data->len - 1;
  void** el = (void**)(b->data + 1);
  for (int32_t i = 0; i < b->size; i++) {
    void* cur = el[(b->head + i) & mask];
    if (cur == elem || (elem && cur && jvmObjectEquals(elem, cur)))
      return i;
  }
  return -1;
}

static JHeader* jvmDqToArray(void* dq) {
  JDequeFields* b = dqBody(dq);
  JHeader* res = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), b->size);
  if (b->data && b->size > 0) {
    int32_t mask = b->data->len - 1;
    void** src = (void**)(b->data + 1);
    void** dst = (void**)(res + 1);
    for (int32_t i = 0; i < b->size; i++)
      dst[i] = src[(b->head + i) & mask];
  }
  return res;
}

static void* jvmDqIterator(void* dq) {
  JHeader* arr = jvmDqToArray(dq);
  return jvmMakeItr(arr, arr->len);
}

// --- java/util/PriorityQueue (binary min-heap) ---

struct JPqFields {
  JHeader* data;
  JHeader* comparator;
  int32_t size;
};
static_assert(offsetof(JPqFields, comparator) == 8 && offsetof(JPqFields, size) == 16, "JPqFields");

static JPqFields* pqBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JPqFields*)((JHeader*)p + 1);
}

static void jvmPqInit(void* pq, int32_t cap, void* cmp) {
  JPqFields* b = pqBody(pq);
  b->data = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), std::max(cap, 11));
  b->comparator = (JHeader*)cmp;
  b->size = 0;
}

static int32_t jvmPqOffer(void* pq, void* elem) {
  if (!elem)
    jvmThrowNew("java/lang/NullPointerException", "");
  JPqFields* b = pqBody(pq);
  if (!b->data)
    jvmPqInit(pq, 11, b->comparator);
  if (b->size >= b->data->len) {
    int32_t newCap = b->data->len * 2;
    JHeader* na = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), newCap);
    memcpy(na + 1, b->data + 1, (size_t)b->size * sizeof(void*));
    b->data = na;
  }
  void** el = (void**)(b->data + 1);
  int32_t k = b->size++;
  while (k > 0) {
    int32_t parent = (k - 1) >> 1;
    if (jvmCompareObjects(elem, el[parent], b->comparator) >= 0)
      break;
    el[k] = el[parent];
    k = parent;
  }
  el[k] = elem;
  return 1;
}

static void* jvmPqPoll(void* pq) {
  JPqFields* b = pqBody(pq);
  if (b->size == 0 || !b->data)
    return nullptr;
  void** el = (void**)(b->data + 1);
  void* res = el[0];
  int32_t n = --b->size;
  void* x = el[n];
  el[n] = nullptr;
  if (n > 0) {
    int32_t k = 0;
    int32_t half = n >> 1;
    while (k < half) {
      int32_t child = (k << 1) + 1;
      void* c = el[child];
      int32_t right = child + 1;
      if (right < n && jvmCompareObjects(c, el[right], b->comparator) > 0) {
        child = right;
        c = el[right];
      }
      if (jvmCompareObjects(x, c, b->comparator) <= 0)
        break;
      el[k] = c;
      k = child;
    }
    el[k] = x;
  }
  return res;
}

static void* jvmPqPeek(void* pq) {
  JPqFields* b = pqBody(pq);
  return b->size == 0 || !b->data ? nullptr : ((void**)(b->data + 1))[0];
}

// --- java/util/TreeMap (AVL balanced BST) ---

struct JTreeNodeFields {
  JHeader* key;
  JHeader* val;
  JHeader* left;
  JHeader* right;
  int32_t height;
};
struct JTreeMapFields {
  JHeader* root;
  JHeader* comparator;
  int32_t size;
};
static_assert(offsetof(JTreeNodeFields, height) == 32 && offsetof(JTreeMapFields, size) == 16, "JTreeFields");

static JTreeMapFields* tmBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JTreeMapFields*)((JHeader*)p + 1);
}
static JTreeNodeFields* tnBody(JHeader* n) { return (JTreeNodeFields*)(n + 1); }
static int32_t tnHeight(JHeader* n) { return n ? tnBody(n)->height : 0; }
static void tnUpdate(JHeader* n) {
  JTreeNodeFields* f = tnBody(n);
  f->height = 1 + std::max(tnHeight(f->left), tnHeight(f->right));
}
static JHeader* tnRotRight(JHeader* y) {
  JHeader* x = tnBody(y)->left;
  JHeader* t2 = tnBody(x)->right;
  tnBody(x)->right = y;
  tnBody(y)->left = t2;
  tnUpdate(y);
  tnUpdate(x);
  return x;
}
static JHeader* tnRotLeft(JHeader* x) {
  JHeader* y = tnBody(x)->right;
  JHeader* t2 = tnBody(y)->left;
  tnBody(y)->left = x;
  tnBody(x)->right = t2;
  tnUpdate(x);
  tnUpdate(y);
  return y;
}
static JHeader* tnBalance(JHeader* n) {
  tnUpdate(n);
  int32_t bf = tnHeight(tnBody(n)->left) - tnHeight(tnBody(n)->right);
  if (bf > 1) {
    if (tnHeight(tnBody(tnBody(n)->left)->right) > tnHeight(tnBody(tnBody(n)->left)->left))
      tnBody(n)->left = tnRotLeft(tnBody(n)->left);
    return tnRotRight(n);
  }
  if (bf < -1) {
    if (tnHeight(tnBody(tnBody(n)->right)->left) > tnHeight(tnBody(tnBody(n)->right)->right))
      tnBody(n)->right = tnRotRight(tnBody(n)->right);
    return tnRotLeft(n);
  }
  return n;
}

static JHeader* tmInsertRec(JHeader* node, void* k, void* v, void* cmp, void*& oldVal, bool& inserted) {
  if (!node) {
    JHeader* nn = jvmNewObjRaw(gRt->clsTreeMapNode);
    JTreeNodeFields* f = tnBody(nn);
    f->key = (JHeader*)k;
    f->val = (JHeader*)v;
    f->height = 1;
    inserted = true;
    return nn;
  }
  JTreeNodeFields* f = tnBody(node);
  int32_t c = jvmCompareObjects(k, f->key, cmp);
  if (c < 0)
    f->left = tmInsertRec(f->left, k, v, cmp, oldVal, inserted);
  else if (c > 0)
    f->right = tmInsertRec(f->right, k, v, cmp, oldVal, inserted);
  else {
    oldVal = f->val;
    f->val = (JHeader*)v;
    return node;
  }
  return tnBalance(node);
}

static JHeader* tmRemoveRec(JHeader* node, void* k, void* cmp, void*& oldVal, bool& removed) {
  if (!node)
    return nullptr;
  JTreeNodeFields* f = tnBody(node);
  int32_t c = jvmCompareObjects(k, f->key, cmp);
  if (c < 0)
    f->left = tmRemoveRec(f->left, k, cmp, oldVal, removed);
  else if (c > 0)
    f->right = tmRemoveRec(f->right, k, cmp, oldVal, removed);
  else {
    if (!removed) {
      oldVal = f->val;
      removed = true;
    }
    if (!f->left)
      return f->right;
    if (!f->right)
      return f->left;
    JHeader* succ = f->right;
    while (tnBody(succ)->left)
      succ = tnBody(succ)->left;
    f->key = tnBody(succ)->key;
    f->val = tnBody(succ)->val;
    void* dummy = nullptr;
    bool dummyRem = true;
    f->right = tmRemoveRec(f->right, f->key, cmp, dummy, dummyRem);
  }
  return tnBalance(node);
}

static void* jvmTmPut(void* tm, void* k, void* v) {
  JTreeMapFields* b = tmBody(tm);
  void* oldVal = nullptr;
  bool inserted = false;
  b->root = tmInsertRec(b->root, k, v, b->comparator, oldVal, inserted);
  if (inserted)
    b->size++;
  return oldVal;
}

static JHeader* tmFindNode(void* tm, void* k) {
  JTreeMapFields* b = tmBody(tm);
  JHeader* cur = b->root;
  while (cur) {
    JTreeNodeFields* f = tnBody(cur);
    int32_t c = jvmCompareObjects(k, f->key, b->comparator);
    if (c < 0)
      cur = f->left;
    else if (c > 0)
      cur = f->right;
    else
      return cur;
  }
  return nullptr;
}

static void* jvmTmRemove(void* tm, void* k) {
  JTreeMapFields* b = tmBody(tm);
  void* oldVal = nullptr;
  bool removed = false;
  b->root = tmRemoveRec(b->root, k, b->comparator, oldVal, removed);
  if (removed)
    b->size--;
  return oldVal;
}

static void tmInOrder(JHeader* n, void* list, bool takeVals) {
  if (!n)
    return;
  JTreeNodeFields* f = tnBody(n);
  tmInOrder(f->left, list, takeVals);
  jvmAlAdd(list, takeVals ? (void*)f->val : (void*)f->key);
  tmInOrder(f->right, list, takeVals);
}

static void* jvmTmExtractList(void* tm, bool takeVals) {
  JTreeMapFields* b = tmBody(tm);
  JHeader* list = jvmNewObjRaw(gRt->clsArrayList);
  jvmAlInit(list, b->size);
  tmInOrder(b->root, list, takeVals);
  return list;
}

static void* jvmTmFirstKey(void* tm) {
  JHeader* cur = tmBody(tm)->root;
  if (!cur)
    jvmThrowNew("java/util/NoSuchElementException", "");
  while (tnBody(cur)->left)
    cur = tnBody(cur)->left;
  return tnBody(cur)->key;
}

static void* jvmTmLastKey(void* tm) {
  JHeader* cur = tmBody(tm)->root;
  if (!cur)
    jvmThrowNew("java/util/NoSuchElementException", "");
  while (tnBody(cur)->right)
    cur = tnBody(cur)->right;
  return tnBody(cur)->key;
}

// --- Polymorphic List / Map / Collection / Queue / Deque Dispatchers ---

static void* unmodInner(void* ul) {
  if (!ul)
    jvmThrowNew("java/lang/NullPointerException", "");
  void* inner = nullptr;
  memcpy(&inner, (JHeader*)ul + 1, sizeof(inner));
  return inner;
}

static int32_t jvmListSize(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlSize(c);
  if (cls == gRt->clsLinkedList || cls == gRt->clsArrayDeque)
    return dqBody(c)->size;
  if (cls == gRt->clsPriorityQueue)
    return pqBody(c)->size;
  if (cls == gRt->clsHashSet)
    return jvmHsSize(c);
  if (cls == gRt->clsLinkedHashSet)
    return jvmLhsSize(c);
  if (cls == gRt->clsTreeSet)
    return jvmTsSize(c);
  if (cls == gRt->clsArrayBlockingQueue || cls == gRt->clsLinkedBlockingQueue)
    return jvmBqSize(c);
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    return jvmListSize(unmodInner(c));
  return jvmAlSize(c);
}

static void* jvmListGet(void* c, int32_t idx) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlGet(c, idx);
  if (cls == gRt->clsLinkedList)
    return jvmDqGet(c, idx);
  if (cls == gRt->clsUnmodList)
    return jvmListGet(unmodInner(c), idx);
  return jvmAlGet(c, idx);
}

static void* jvmListSet(void* c, int32_t idx, void* val) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsLinkedList)
    return jvmDqSet(c, idx, val);
  return jvmAlSet(c, idx, val);
}

static int32_t jvmListAdd(void* c, void* elem) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlAdd(c, elem);
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsLinkedList || cls == gRt->clsArrayDeque)
    return jvmDqAddLast(c, elem), 1;
  if (cls == gRt->clsPriorityQueue)
    return jvmPqOffer(c, elem);
  if (cls == gRt->clsHashSet)
    return jvmHsAdd(c, elem);
  if (cls == gRt->clsLinkedHashSet)
    return jvmLhsAdd(c, elem);
  if (cls == gRt->clsTreeSet)
    return jvmTsAdd(c, elem);
  if (cls == gRt->clsArrayBlockingQueue || cls == gRt->clsLinkedBlockingQueue) {
    if (!jvmBqOffer(c, elem))
      jvmThrowNew("java/lang/IllegalStateException", "Queue full");
    return 1;
  }
  return jvmAlAdd(c, elem);
}

static void jvmListAddAt(void* c, int32_t idx, void* elem) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlAddAt(c, idx, elem);
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsLinkedList)
    return jvmDqAddAt(c, idx, elem);
  jvmAlAddAt(c, idx, elem);
}

static void* jvmListRemoveAt(void* c, int32_t idx) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlRemoveAt(c, idx);
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsLinkedList)
    return jvmDqRemoveAt(c, idx);
  return jvmAlRemoveAt(c, idx);
}

static int32_t jvmListRemoveObj(void* c, void* elem) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlRemoveObj(c, elem);
  if (cls == gRt->clsHashSet)
    return jvmHsRemove(c, elem);
  if (cls == gRt->clsLinkedHashSet)
    return jvmLhsRemove(c, elem);
  if (cls == gRt->clsTreeSet)
    return jvmTsRemove(c, elem);
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsLinkedList || cls == gRt->clsArrayDeque) {
    int32_t i = jvmDqIndexOf(c, elem);
    if (i < 0)
      return 0;
    jvmDqRemoveAt(c, i);
    return 1;
  }
  return jvmAlRemoveObj(c, elem);
}

static int32_t jvmListContains(void* c, void* elem) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsArrayList)
    return jvmAlContains(c, elem);
  if (cls == gRt->clsHashSet)
    return jvmHsContains(c, elem);
  if (cls == gRt->clsLinkedHashSet)
    return jvmLhsContains(c, elem);
  if (cls == gRt->clsTreeSet)
    return jvmTsContains(c, elem);
  if (cls == gRt->clsArrayBlockingQueue || cls == gRt->clsLinkedBlockingQueue)
    return jvmBqContains(c, elem);
  if (cls == gRt->clsLinkedList || cls == gRt->clsArrayDeque)
    return jvmDqIndexOf(c, elem) >= 0 ? 1 : 0;
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    return jvmListContains(unmodInner(c), elem);
  if (cls == gRt->clsPriorityQueue) {
    JPqFields* b = pqBody(c);
    if (!b->data)
      return 0;
    void** el = (void**)(b->data + 1);
    for (int32_t i = 0; i < b->size; i++)
      if (el[i] == elem || (elem && el[i] && jvmObjectEquals(elem, el[i])))
        return 1;
    return 0;
  }
  return jvmAlContains(c, elem);
}

static int32_t jvmListIndexOf(void* c, void* elem) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsLinkedList)
    return jvmDqIndexOf(c, elem);
  if (cls == gRt->clsUnmodList)
    return jvmListIndexOf(unmodInner(c), elem);
  return jvmAlIndexOf(c, elem);
}

static void jvmListClear(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsHashSet)
    return jvmHsClear(c);
  if (cls == gRt->clsLinkedHashSet)
    return jvmLhsClear(c);
  if (cls == gRt->clsTreeSet)
    return jvmTsClear(c);
  if (cls == gRt->clsArrayBlockingQueue || cls == gRt->clsLinkedBlockingQueue)
    return jvmBqClear(c);
  if (cls == gRt->clsLinkedList || cls == gRt->clsArrayDeque) {
    JDequeFields* b = dqBody(c);
    b->head = 0;
    b->size = 0;
    return;
  }
  if (cls == gRt->clsPriorityQueue) {
    pqBody(c)->size = 0;
    return;
  }
  jvmAlClear(c);
}

static void* jvmListIterator(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsHashSet)
    return jvmHsIterator(c);
  if (cls == gRt->clsLinkedHashSet)
    return jvmLhsIterator(c);
  if (cls == gRt->clsTreeSet)
    return jvmTsIterator(c);
  if (cls == gRt->clsArrayBlockingQueue || cls == gRt->clsLinkedBlockingQueue)
    return jvmBqIterator(c);
  if (cls == gRt->clsLinkedList || cls == gRt->clsArrayDeque)
    return jvmDqIterator(c);
  if (cls == gRt->clsPriorityQueue) {
    JPqFields* b = pqBody(c);
    return jvmMakeItr(b->data, b->size);
  }
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    return jvmListIterator(unmodInner(c));
  return jvmAlIterator(c);
}

static void* jvmMapPut(void* m, void* k, void* v) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsTreeMap)
    return jvmTmPut(m, k, v);
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmPut(m, k, v);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmPut(m, k, v);
  return jvmHmPut(m, k, v);
}
static void* jvmMapGet(void* m, void* k) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    return jvmMapGet(unmodInner(m), k);
  if (cls == gRt->clsTreeMap) {
    JHeader* n = tmFindNode(m, k);
    return n ? (void*)tnBody(n)->val : nullptr;
  }
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmGet(m, k);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmGet(m, k);
  return jvmHmGet(m, k);
}
static void* jvmMapGetOrDefault(void* m, void* k, void* def) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    return jvmMapGetOrDefault(unmodInner(m), k, def);
  if (cls == gRt->clsTreeMap) {
    JHeader* n = tmFindNode(m, k);
    return n ? (void*)tnBody(n)->val : def;
  }
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmGetOrDefault(m, k, def);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmGetOrDefault(m, k, def);
  return jvmHmGetOrDefault(m, k, def);
}
static int32_t jvmMapContainsKey(void* m, void* k) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    return jvmMapContainsKey(unmodInner(m), k);
  if (cls == gRt->clsTreeMap)
    return tmFindNode(m, k) ? 1 : 0;
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmContainsKey(m, k);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmContainsKey(m, k);
  return jvmHmContainsKey(m, k);
}
static void* jvmMapRemove(void* m, void* k) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsTreeMap)
    return jvmTmRemove(m, k);
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmRemove(m, k);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmRemove(m, k);
  return jvmHmRemove(m, k);
}
static int32_t jvmMapSize(void* m) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    return jvmMapSize(unmodInner(m));
  if (cls == gRt->clsTreeMap)
    return tmBody(m)->size;
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmSize(m);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmSize(m);
  return jvmHmSize(m);
}
static int32_t jvmMapIsEmpty(void* m) { return jvmMapSize(m) == 0 ? 1 : 0; }
static void jvmMapClear(void* m) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  if (cls == gRt->clsTreeMap) {
    tmBody(m)->root = nullptr;
    tmBody(m)->size = 0;
  } else if (cls == gRt->clsLinkedHashMap)
    jvmLhmClear(m);
  else if (cls == gRt->clsConcurrentHashMap)
    jvmChmClear(m);
  else
    jvmHmClear(m);
}
static void* jvmMapKeySet(void* m) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    return jvmMapKeySet(unmodInner(m));
  if (cls == gRt->clsTreeMap)
    return jvmTmExtractList(m, false);
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmExtractList(m, false);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmKeySet(m);
  return jvmHmKeySet(m);
}
static void* jvmMapValues(void* m) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)m)->cls;
  if (cls == gRt->clsUnmodMap)
    return jvmMapValues(unmodInner(m));
  if (cls == gRt->clsTreeMap)
    return jvmTmExtractList(m, true);
  if (cls == gRt->clsLinkedHashMap)
    return jvmLhmExtractList(m, true);
  if (cls == gRt->clsConcurrentHashMap)
    return jvmChmValues(m);
  return jvmHmValues(m);
}

// --- java/util/Collections, Objects, Optional, StringTokenizer ---

static void jvmCollectionsSort(void* list, void* cmp) {
  int32_t n = jvmListSize(list);
  std::vector<void*> tmp((size_t)n);
  for (int32_t i = 0; i < n; i++)
    tmp[(size_t)i] = jvmListGet(list, i);
  std::stable_sort(tmp.begin(), tmp.end(), [&](void* a, void* b) { return jvmCompareObjects(a, b, cmp) < 0; });
  for (int32_t i = 0; i < n; i++)
    jvmListSet(list, i, tmp[(size_t)i]);
}

static void jvmCollectionsReverse(void* list) {
  int32_t n = jvmListSize(list);
  for (int32_t i = 0, j = n - 1; i < j; i++, j--) {
    void* a = jvmListGet(list, i);
    void* b = jvmListGet(list, j);
    jvmListSet(list, i, b);
    jvmListSet(list, j, a);
  }
}

static void* jvmCollectionsMinMax(void* coll, void* cmp, bool isMax) {
  void* itr = jvmListIterator(coll);
  if (!jvmItrHasNext(itr))
    jvmThrowNew("java/util/NoSuchElementException", "");
  void* best = jvmItrNext(itr);
  while (jvmItrHasNext(itr)) {
    void* cur = jvmItrNext(itr);
    int32_t c = jvmCompareObjects(cur, best, cmp);
    if (isMax ? (c > 0) : (c < 0))
      best = cur;
  }
  return best;
}

struct JStrTokFields {
  JHeader* str;
  JHeader* delim;
  int32_t pos;
  uint8_t retDelims;
};
static_assert(offsetof(JStrTokFields, pos) == 16 && offsetof(JStrTokFields, retDelims) == 20, "JStrTokFields");

static bool stIsDelim(char c, JHeader* delim) {
  if (!delim)
    return false;
  const char* d = jstrData(delim);
  for (int32_t i = 0; i < delim->len; i++)
    if (d[i] == c)
      return true;
  return false;
}

static int32_t stSkipDelims(JStrTokFields* st, int32_t start) {
  if (!st->str)
    return start;
  const char* s = jstrData(st->str);
  int32_t p = start;
  while (!st->retDelims && p < st->str->len && stIsDelim(s[p], st->delim))
    p++;
  return p;
}

static int32_t stScanToken(JStrTokFields* st, int32_t start) {
  const char* s = jstrData(st->str);
  int32_t p = start;
  if (st->retDelims && p < st->str->len && stIsDelim(s[p], st->delim))
    return p + 1;
  while (p < st->str->len && !stIsDelim(s[p], st->delim))
    p++;
  return p;
}

// --- java/math/BigInteger (backed by shared VmBigInt) ---

struct JBigIntFields {
  JHeader* mag;  // T_INT array of little-endian uint32_t limbs
  int32_t sign;
};
static_assert(offsetof(JBigIntFields, mag) == 0 && offsetof(JBigIntFields, sign) == 8, "JBigIntFields");

static JBigIntFields* biBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JBigIntFields*)((JHeader*)p + 1);
}

static VmBigInt biToVm(void* p) {
  JBigIntFields* b = biBody(p);
  VmBigInt v;
  if (b->sign == 0 || !b->mag || b->mag->len == 0)
    return v;
  v.neg = b->sign < 0;
  const uint32_t* src = (const uint32_t*)(b->mag + 1);
  v.d.assign(src, src + b->mag->len);
  return v;
}

static void biStoreVm(JBigIntFields* b, const VmBigInt& v) {
  if (v.isZero()) {
    b->sign = 0;
    b->mag = nullptr;
    return;
  }
  b->sign = v.neg ? -1 : 1;
  b->mag = (JHeader*)jvmNewArray(10, (int32_t)v.d.size());
  memcpy(b->mag + 1, v.d.data(), v.d.size() * 4);
}

static JHeader* biFromVm(const VmBigInt& v) {
  JHeader* h = jvmNewObjRaw(gRt->clsBigInteger);
  biStoreVm((JBigIntFields*)(h + 1), v);
  return h;
}

static JHeader* jvmBigIntValueOf(int64_t v) { return biFromVm(VmBigInt::fromI64(v)); }

static void jvmBigIntInitStr(void* bi, void* strObj, int32_t radix) {
  if (!strObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (radix < 2 || radix > 36)
    jvmThrowNew("java/lang/NumberFormatException", "Radix out of range");
  std::string s = jstrToStd(strObj);
  if (s.empty())
    jvmThrowNew("java/lang/NumberFormatException", "Zero length BigInteger");
  bool ok = true;
  VmBigInt v = VmBigInt::fromStr(s, radix, &ok);
  if (!ok)
    jvmThrowNew("java/lang/NumberFormatException", s);
  biStoreVm(biBody(bi), v);
}

static int32_t jvmBigIntCompareTo(void* a, void* b) { return VmBigInt::cmp(biToVm(a), biToVm(b)); }

static int32_t jvmBigIntHashCode(void* bi) {
  VmBigInt v = biToVm(bi);
  uint32_t h = 0;
  for (size_t i = v.d.size(); i-- > 0;)
    h = h * 31u + v.d[i];
  return (int32_t)(h * (uint32_t)v.signum());
}

static JHeader* jvmBigIntAdd(void* a, void* b) { return biFromVm(VmBigInt::add(biToVm(a), biToVm(b))); }
static JHeader* jvmBigIntNegate(void* a) { return biFromVm(VmBigInt::negate(biToVm(a))); }
static JHeader* jvmBigIntAbs(void* a) { return biBody(a)->sign >= 0 ? (JHeader*)a : biFromVm(VmBigInt::abs(biToVm(a))); }
static JHeader* jvmBigIntSub(void* a, void* b) { return biFromVm(VmBigInt::sub(biToVm(a), biToVm(b))); }
static JHeader* jvmBigIntMul(void* a, void* b) { return biFromVm(VmBigInt::mul(biToVm(a), biToVm(b))); }

static JHeader* jvmBigIntDiv(void* a, void* b) {
  VmBigInt q, r;
  if (!VmBigInt::divMod(biToVm(a), biToVm(b), q, r))
    jvmThrowNew("java/lang/ArithmeticException", "BigInteger divide by zero");
  return biFromVm(q);
}

static JHeader* jvmBigIntRem(void* a, void* b) {
  VmBigInt q, r;
  if (!VmBigInt::divMod(biToVm(a), biToVm(b), q, r))
    jvmThrowNew("java/lang/ArithmeticException", "BigInteger divide by zero");
  return biFromVm(r);
}

static JHeader* jvmBigIntMod(void* a, void* m) {
  if (biBody(m)->sign <= 0)
    jvmThrowNew("java/lang/ArithmeticException", "BigInteger: modulus not positive");
  VmBigInt q, r;
  VmBigInt vm = biToVm(m);
  VmBigInt::divMod(biToVm(a), vm, q, r);
  return biFromVm(r.neg ? VmBigInt::add(r, vm) : r);
}

static JHeader* jvmBigIntPow(void* a, int32_t exp) {
  if (exp < 0)
    jvmThrowNew("java/lang/ArithmeticException", "Negative exponent");
  return biFromVm(VmBigInt::pow(biToVm(a), (uint64_t)exp));
}

static JHeader* jvmBigIntGcd(void* a, void* b) { return biFromVm(VmBigInt::gcd(biToVm(a), biToVm(b))); }
static int64_t jvmBigIntLongValue(void* a) { return biToVm(a).toI64(); }
static std::string jvmBigIntToStdString(void* bi, int32_t radix) { return biToVm(bi).toStr(radix); }

// --- Self-Contained Regex Engine (java/util/regex/Pattern & Matcher) ---

struct RxClass {
  uint64_t bits[4] = {};
  void set(uint8_t c) { bits[c >> 6] |= 1ULL << (c & 63); }
  bool test(uint8_t c) const { return (bits[c >> 6] & (1ULL << (c & 63))) != 0; }
  void invert() {
    for (int i = 0; i < 4; i++)
      bits[i] = ~bits[i];
  }
  void addRange(uint8_t lo, uint8_t hi) {
    for (int c = lo; c <= hi; c++)
      set((uint8_t)c);
  }
};

enum RxOp : uint8_t {
  RX_MATCH,
  RX_CHAR,
  RX_ANY,
  RX_CLASS,
  RX_ANCHOR,  // arg: '^', '$', 'b', 'B'
  RX_JMP,
  RX_SPLIT,
  RX_SAVE,
};

struct RxInst {
  RxOp op;
  int32_t x = 0, y = 0;
};

struct RxProg {
  std::vector<RxInst> code;
  std::vector<RxClass> classes;
  int32_t numGroups = 0;
  int32_t flags = 0;
};
static void deleteRxProg(RxProg* p) { delete p; }

struct RxCompiler {
  const std::string& pat;
  size_t pos = 0;
  RxProg prog;
  bool ok = true;

  static uint8_t toLowerAscii(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c - 'A' + 'a') : c; }

  static void addEscapeClass(RxClass& cls, char esc) {
    if (esc == 'd' || esc == 'D') {
      RxClass tmp;
      tmp.addRange('0', '9');
      if (esc == 'D')
        tmp.invert();
      for (int i = 0; i < 4; i++)
        cls.bits[i] |= tmp.bits[i];
    } else if (esc == 'w' || esc == 'W') {
      RxClass tmp;
      tmp.addRange('0', '9');
      tmp.addRange('A', 'Z');
      tmp.addRange('a', 'z');
      tmp.set('_');
      if (esc == 'W')
        tmp.invert();
      for (int i = 0; i < 4; i++)
        cls.bits[i] |= tmp.bits[i];
    } else if (esc == 's' || esc == 'S') {
      RxClass tmp;
      tmp.set(' ');
      tmp.set('\t');
      tmp.set('\n');
      tmp.set('\r');
      tmp.set('\f');
      tmp.set('\v');
      if (esc == 'S')
        tmp.invert();
      for (int i = 0; i < 4; i++)
        cls.bits[i] |= tmp.bits[i];
    }
  }

  static char unescapeChar(char c) {
    if (c == 'n')
      return '\n';
    if (c == 'r')
      return '\r';
    if (c == 't')
      return '\t';
    if (c == 'f')
      return '\f';
    return c;
  }

  void applyCaseInsensitive(RxClass& cls) const {
    if (!(prog.flags & 2))
      return;
    for (int c = 'A'; c <= 'Z'; c++)
      if (cls.test((uint8_t)c) || cls.test((uint8_t)(c - 'A' + 'a'))) {
        cls.set((uint8_t)c);
        cls.set((uint8_t)(c - 'A' + 'a'));
      }
  }

  std::vector<RxInst> parseAlt() {
    std::vector<RxInst> left = parseSeq();
    while (ok && pos < pat.size() && pat[pos] == '|') {
      pos++;
      std::vector<RxInst> right = parseSeq();
      std::vector<RxInst> out;
      // SPLIT +1, left.size()+2; left...; JMP end; right...
      out.push_back({RX_SPLIT, 1, (int32_t)left.size() + 2});
      for (RxInst ins : left) {
        if (ins.op == RX_JMP || ins.op == RX_SPLIT) {
          ins.x += 1;
          ins.y += 1;
        }
        out.push_back(ins);
      }
      int32_t jmpTarget = (int32_t)(left.size() + 2 + right.size());
      out.push_back({RX_JMP, jmpTarget, 0});
      int32_t rOff = (int32_t)out.size();
      for (RxInst ins : right) {
        if (ins.op == RX_JMP || ins.op == RX_SPLIT) {
          ins.x += rOff;
          ins.y += rOff;
        }
        out.push_back(ins);
      }
      left = std::move(out);
    }
    return left;
  }

  static void appendCode(std::vector<RxInst>& dst, const std::vector<RxInst>& src) {
    int32_t off = (int32_t)dst.size();
    for (RxInst ins : src) {
      if (ins.op == RX_JMP || ins.op == RX_SPLIT) {
        ins.x += off;
        ins.y += off;
      }
      dst.push_back(ins);
    }
  }

  std::vector<RxInst> parseSeq() {
    std::vector<RxInst> seq;
    while (ok && pos < pat.size() && pat[pos] != '|' && pat[pos] != ')') {
      std::vector<RxInst> atom = parseAtom();
      if (!ok)
        return {};
      // Check quantifier: *, +, ?, {n}, {n,}, {n,m} + optional lazy '?'
      if (pos < pat.size() && (pat[pos] == '*' || pat[pos] == '+' || pat[pos] == '?' || pat[pos] == '{')) {
        int32_t minR = 0, maxR = -1;
        if (pat[pos] == '*') {
          minR = 0;
          maxR = -1;
          pos++;
        } else if (pat[pos] == '+') {
          minR = 1;
          maxR = -1;
          pos++;
        } else if (pat[pos] == '?') {
          minR = 0;
          maxR = 1;
          pos++;
        } else {
          size_t save = pos++;
          int32_t a = 0;
          bool hasA = false;
          while (pos < pat.size() && pat[pos] >= '0' && pat[pos] <= '9') {
            a = a * 10 + (pat[pos++] - '0');
            hasA = true;
          }
          if (hasA && pos < pat.size() && pat[pos] == '}') {
            pos++;
            minR = maxR = a;
          } else if (hasA && pos < pat.size() && pat[pos] == ',') {
            pos++;
            if (pos < pat.size() && pat[pos] == '}') {
              pos++;
              minR = a;
              maxR = -1;
            } else {
              int32_t b = 0;
              bool hasB = false;
              while (pos < pat.size() && pat[pos] >= '0' && pat[pos] <= '9') {
                b = b * 10 + (pat[pos++] - '0');
                hasB = true;
              }
              if (hasB && pos < pat.size() && pat[pos] == '}') {
                pos++;
                minR = a;
                maxR = b;
              } else {
                pos = save;
                appendCode(seq, atom);
                continue;
              }
            }
          } else {
            pos = save;
            appendCode(seq, atom);
            continue;
          }
        }
        bool lazy = false;
        if (pos < pat.size() && pat[pos] == '?') {
          lazy = true;
          pos++;
        }
        std::vector<RxInst> qcode;
        for (int32_t i = 0; i < minR; i++)
          appendCode(qcode, atom);
        if (maxR < 0) {
          int32_t loopStart = (int32_t)qcode.size();
          int32_t bodyStart = loopStart + 1;
          int32_t afterLoop = bodyStart + (int32_t)atom.size() + 1;
          qcode.push_back({RX_SPLIT, lazy ? afterLoop : bodyStart, lazy ? bodyStart : afterLoop});
          appendCode(qcode, atom);
          qcode.push_back({RX_JMP, loopStart, 0});
        } else {
          for (int32_t i = minR; i < maxR; i++) {
            int32_t splitAt = (int32_t)qcode.size();
            int32_t bodyStart = splitAt + 1;
            int32_t after = bodyStart + (int32_t)atom.size();
            qcode.push_back({RX_SPLIT, lazy ? after : bodyStart, lazy ? bodyStart : after});
            appendCode(qcode, atom);
          }
        }
        appendCode(seq, qcode);
      } else {
        appendCode(seq, atom);
      }
    }
    return seq;
  }

  std::vector<RxInst> parseAtom() {
    char c = pat[pos++];
    if (c == '(') {
      bool capturing = true;
      if (pos + 1 < pat.size() && pat[pos] == '?' && pat[pos + 1] == ':') {
        capturing = false;
        pos += 2;
      }
      int32_t grp = capturing ? ++prog.numGroups : -1;
      std::vector<RxInst> inner = parseAlt();
      if (pos >= pat.size() || pat[pos] != ')') {
        ok = false;
        return {};
      }
      pos++;
      if (!capturing)
        return inner;
      std::vector<RxInst> out;
      out.push_back({RX_SAVE, grp * 2, 0});
      appendCode(out, inner);
      out.push_back({RX_SAVE, grp * 2 + 1, 0});
      return out;
    }
    if (c == '[') {
      RxClass cls;
      bool neg = false;
      if (pos < pat.size() && pat[pos] == '^') {
        neg = true;
        pos++;
      }
      bool first = true;
      while (pos < pat.size() && (first || pat[pos] != ']')) {
        first = false;
        if (pat[pos] == '\\' && pos + 1 < pat.size()) {
          char e = pat[pos + 1];
          pos += 2;
          if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
            addEscapeClass(cls, e);
            continue;
          }
          uint8_t lo = (uint8_t)unescapeChar(e);
          if (pos + 1 < pat.size() && pat[pos] == '-' && pat[pos + 1] != ']') {
            pos++;
            uint8_t hi = (uint8_t)(pat[pos] == '\\' && pos + 1 < pat.size() ? unescapeChar(pat[++pos]) : pat[pos]);
            pos++;
            cls.addRange(lo, hi);
          } else
            cls.set(lo);
        } else {
          uint8_t lo = (uint8_t)pat[pos++];
          if (pos + 1 < pat.size() && pat[pos] == '-' && pat[pos + 1] != ']') {
            pos++;
            uint8_t hi = (uint8_t)(pat[pos] == '\\' && pos + 1 < pat.size() ? unescapeChar(pat[++pos]) : pat[pos]);
            pos++;
            cls.addRange(lo, hi);
          } else
            cls.set(lo);
        }
      }
      if (pos >= pat.size() || pat[pos] != ']') {
        ok = false;
        return {};
      }
      pos++;
      applyCaseInsensitive(cls);
      if (neg)
        cls.invert();
      int32_t ci = (int32_t)prog.classes.size();
      prog.classes.push_back(cls);
      return {{RX_CLASS, ci, 0}};
    }
    if (c == '.')
      return {{RX_ANY, 0, 0}};
    if (c == '^' || c == '$')
      return {{RX_ANCHOR, (int32_t)c, 0}};
    if (c == '\\') {
      if (pos >= pat.size()) {
        ok = false;
        return {};
      }
      char e = pat[pos++];
      if (e == 'b' || e == 'B')
        return {{RX_ANCHOR, (int32_t)e, 0}};
      if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
        RxClass cls;
        addEscapeClass(cls, e);
        int32_t ci = (int32_t)prog.classes.size();
        prog.classes.push_back(cls);
        return {{RX_CLASS, ci, 0}};
      }
      return {{RX_CHAR, (int32_t)(uint8_t)unescapeChar(e), 0}};
    }
    return {{RX_CHAR, (int32_t)(uint8_t)c, 0}};
  }

  bool compile(int32_t flags) {
    prog.flags = flags;
    prog.code.push_back({RX_SAVE, 0, 0});
    std::vector<RxInst> body = parseAlt();
    if (!ok || pos != pat.size())
      return false;
    appendCode(prog.code, body);
    prog.code.push_back({RX_SAVE, 1, 0});
    prog.code.push_back({RX_MATCH, 0, 0});
    return true;
  }
};

static bool rxIsWord(uint8_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

static bool rxMatchAt(const RxProg& prog, const char* s, size_t n, size_t startSp, bool fullMatch, std::vector<int32_t>& outSlots) {
  int32_t nSlots = (prog.numGroups + 1) * 2;
  struct Frame {
    int32_t pc;
    size_t sp;
    std::vector<int32_t> slots;
  };
  std::vector<Frame> stack;
  stack.push_back({0, startSp, std::vector<int32_t>((size_t)nSlots, -1)});
  size_t steps = 0;
  constexpr size_t kMaxSteps = 2000000;

  while (!stack.empty() && steps++ < kMaxSteps) {
    Frame cur = std::move(stack.back());
    stack.pop_back();
    while (true) {
      const RxInst& ins = prog.code[(size_t)cur.pc];
      if (ins.op == RX_MATCH) {
        if (!fullMatch || cur.sp == n) {
          outSlots = std::move(cur.slots);
          return true;
        }
        break;
      }
      if (ins.op == RX_CHAR) {
        if (cur.sp >= n)
          break;
        uint8_t ch = (uint8_t)s[cur.sp];
        uint8_t want = (uint8_t)ins.x;
        if (prog.flags & 2) {
          ch = RxCompiler::toLowerAscii(ch);
          want = RxCompiler::toLowerAscii(want);
        }
        if (ch != want)
          break;
        cur.sp++;
        cur.pc++;
      } else if (ins.op == RX_ANY) {
        if (cur.sp >= n || (!(prog.flags & 32) && s[cur.sp] == '\n'))
          break;
        cur.sp++;
        cur.pc++;
      } else if (ins.op == RX_CLASS) {
        if (cur.sp >= n || !prog.classes[(size_t)ins.x].test((uint8_t)s[cur.sp]))
          break;
        cur.sp++;
        cur.pc++;
      } else if (ins.op == RX_ANCHOR) {
        bool ok = false;
        if (ins.x == '^')
          ok = (cur.sp == 0) || ((prog.flags & 8) && cur.sp > 0 && s[cur.sp - 1] == '\n');
        else if (ins.x == '$')
          ok = (cur.sp == n) || ((prog.flags & 8) && cur.sp < n && s[cur.sp] == '\n');
        else {
          bool l = cur.sp > 0 && rxIsWord((uint8_t)s[cur.sp - 1]);
          bool r = cur.sp < n && rxIsWord((uint8_t)s[cur.sp]);
          ok = (ins.x == 'b') ? (l != r) : (l == r);
        }
        if (!ok)
          break;
        cur.pc++;
      } else if (ins.op == RX_JMP) {
        cur.pc = ins.x;
      } else if (ins.op == RX_SPLIT) {
        stack.push_back({ins.y, cur.sp, cur.slots});
        cur.pc = ins.x;
      } else if (ins.op == RX_SAVE) {
        if (ins.x >= 0 && ins.x < nSlots)
          cur.slots[(size_t)ins.x] = (int32_t)cur.sp;
        cur.pc++;
      }
    }
  }
  return false;
}

struct JPatternFields {
  JHeader* regex;
  int32_t flags;
  RxProg* prog;
};
struct JMatcherFields {
  JHeader* pattern;
  JHeader* input;
  JHeader* starts;
  JHeader* ends;
  int32_t searchPos;
  uint8_t matched;
};
static_assert(offsetof(JPatternFields, flags) == 8 && offsetof(JPatternFields, prog) == 16, "JPatternFields");
static_assert(offsetof(JMatcherFields, searchPos) == 32 && offsetof(JMatcherFields, matched) == 36, "JMatcherFields");

static RxProg* attachPatternProg(JHeader* patObj, RxProg&& compiled) {
  RxProg* raw = new RxProg(std::move(compiled));
  bool mt = gMultiThreaded.load(std::memory_order_acquire);
  if (mt)
    pthread_mutex_lock(&gHeapMutex);
  gHeap.rxProgs.push_back({patObj, raw});
  if (mt)
    pthread_mutex_unlock(&gHeapMutex);
  ((JPatternFields*)(patObj + 1))->prog = raw;
  return raw;
}

static const RxProg& getPatternProg(void* patObj) {
  if (!patObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JPatternFields* pf = (JPatternFields*)((JHeader*)patObj + 1);
  if (pf->prog)
    return *pf->prog;
  std::string pat = jstrToStd(pf->regex);
  RxCompiler rc{pat, 0, {}, true};
  if (!rc.compile(pf->flags))
    jvmThrowNew("java/util/regex/PatternSyntaxException", "Invalid regex: " + pat);
  return *attachPatternProg((JHeader*)patObj, std::move(rc.prog));
}

static void* jvmPatternCompile(void* regexObj, int32_t flags) {
  if (!regexObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string pat = jstrToStd(regexObj);
  RxCompiler rc{pat, 0, {}, true};
  if (!rc.compile(flags))
    jvmThrowNew("java/util/regex/PatternSyntaxException", "Invalid regex: " + pat);
  JHeader* p = jvmNewObjRaw(gRt->clsPattern);
  JPatternFields* pf = (JPatternFields*)(p + 1);
  pf->regex = (JHeader*)regexObj;
  pf->flags = flags;
  attachPatternProg(p, std::move(rc.prog));
  return p;
}

static void* jvmPatternMatcher(void* patObj, void* inputObj) {
  if (!patObj || !inputObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string s = objectToStdString(inputObj);
  JHeader* m = jvmNewObjRaw(gRt->clsMatcher);
  JMatcherFields* mf = (JMatcherFields*)(m + 1);
  mf->pattern = (JHeader*)patObj;
  mf->input = isJString((JHeader*)inputObj) ? (JHeader*)inputObj : jvmNewString(s.data(), s.size());
  mf->starts = nullptr;
  mf->ends = nullptr;
  mf->searchPos = 0;
  mf->matched = 0;
  return m;
}

static void matcherStoreSlots(JMatcherFields* mf, const std::vector<int32_t>& slots) {
  int32_t nGrp = (int32_t)(slots.size() / 2);
  mf->starts = (JHeader*)jvmNewArray(10, nGrp);
  mf->ends = (JHeader*)jvmNewArray(10, nGrp);
  int32_t* st = (int32_t*)(mf->starts + 1);
  int32_t* en = (int32_t*)(mf->ends + 1);
  for (int32_t g = 0; g < nGrp; g++) {
    st[g] = slots[(size_t)(g * 2)];
    en[g] = slots[(size_t)(g * 2 + 1)];
  }
  mf->matched = 1;
}

static int32_t jvmMatcherFind(void* mObj, int32_t fromPos) {
  if (!mObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMatcherFields* mf = (JMatcherFields*)((JHeader*)mObj + 1);
  const RxProg& prog = getPatternProg(mf->pattern);
  const char* s = jstrData(mf->input);
  size_t n = (size_t)mf->input->len;
  int32_t start = fromPos >= 0 ? fromPos : mf->searchPos;
  std::vector<int32_t> slots;
  for (size_t sp = (size_t)start; sp <= n; sp++) {
    if (rxMatchAt(prog, s, n, sp, false, slots)) {
      matcherStoreSlots(mf, slots);
      int32_t endPos = slots[1];
      mf->searchPos = (endPos == (int32_t)sp) ? endPos + 1 : endPos;
      return 1;
    }
  }
  mf->matched = 0;
  return 0;
}

static int32_t jvmMatcherMatches(void* mObj, bool fullMatch) {
  if (!mObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMatcherFields* mf = (JMatcherFields*)((JHeader*)mObj + 1);
  const RxProg& prog = getPatternProg(mf->pattern);
  std::vector<int32_t> slots;
  if (rxMatchAt(prog, jstrData(mf->input), (size_t)mf->input->len, 0, fullMatch, slots)) {
    matcherStoreSlots(mf, slots);
    mf->searchPos = slots[1];
    return 1;
  }
  mf->matched = 0;
  return 0;
}

static void* jvmMatcherGroup(void* mObj, int32_t grp) {
  if (!mObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMatcherFields* mf = (JMatcherFields*)((JHeader*)mObj + 1);
  if (!mf->matched || !mf->starts || !mf->ends)
    jvmThrowNew("java/lang/IllegalStateException", "No match found");
  if (grp < 0 || grp >= mf->starts->len)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", "No group " + std::to_string(grp));
  int32_t st = ((int32_t*)(mf->starts + 1))[grp];
  int32_t en = ((int32_t*)(mf->ends + 1))[grp];
  if (st < 0 || en < st)
    return nullptr;
  return jvmNewString(jstrData(mf->input) + st, (size_t)(en - st));
}

static void* jvmMatcherReplace(void* mObj, void* replObj, bool all) {
  if (!mObj || !replObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JMatcherFields* mf = (JMatcherFields*)((JHeader*)mObj + 1);
  const RxProg& prog = getPatternProg(mf->pattern);
  const char* s = jstrData(mf->input);
  size_t n = (size_t)mf->input->len;
  std::string repl = jstrToStd(replObj);
  std::string out;
  size_t lastEnd = 0, pos = 0;
  std::vector<int32_t> slots;
  while (pos <= n) {
    bool found = false;
    for (size_t sp = pos; sp <= n; sp++) {
      if (rxMatchAt(prog, s, n, sp, false, slots)) {
        found = true;
        break;
      }
    }
    if (!found)
      break;
    int32_t ms = slots[0], me = slots[1];
    out.append(s + lastEnd, (size_t)(ms - (int32_t)lastEnd));
    // Expand $0..$9 backreferences and \$ / \\ escapes in replacement.
    for (size_t ri = 0; ri < repl.size(); ri++) {
      if (repl[ri] == '\\' && ri + 1 < repl.size()) {
        out.push_back(repl[++ri]);
      } else if (repl[ri] == '$' && ri + 1 < repl.size() && repl[ri + 1] >= '0' && repl[ri + 1] <= '9') {
        int g = repl[++ri] - '0';
        if ((size_t)(g * 2 + 1) < slots.size() && slots[(size_t)(g * 2)] >= 0) {
          int32_t gs = slots[(size_t)(g * 2)], ge = slots[(size_t)(g * 2 + 1)];
          out.append(s + gs, (size_t)(ge - gs));
        }
      } else
        out.push_back(repl[ri]);
    }
    lastEnd = (size_t)me;
    pos = (me == ms) ? (size_t)me + 1 : (size_t)me;
    if (!all)
      break;
  }
  if (lastEnd <= n)
    out.append(s + lastEnd, n - lastEnd);
  return jvmNewString(out.data(), out.size());
}

// --- LinkedHashMap, LinkedHashSet, TreeSet, BitSet, Base64, Scanner ---

struct JLinkedHashMapNodeFields {
  JHeader* key;
  JHeader* val;
  JHeader* prev;
  JHeader* next;
};
struct JLinkedHashMapFields {
  JHeader* map;
  JHeader* head;
  JHeader* tail;
};
struct JTreeSetFields {
  JHeader* map;
};
struct JBitSetFields {
  JHeader* words;
};
struct JBase64EncFields {
  uint8_t isUrl;
  uint8_t doPad;
};
struct JBase64DecFields {
  uint8_t isUrl;
};
struct JScannerFields {
  JHeader* src;
  JHeader* delim;
  int32_t pos;
};
static_assert(offsetof(JLinkedHashMapNodeFields, next) == 24 && offsetof(JLinkedHashMapFields, tail) == 16, "LHM");
static_assert(offsetof(JScannerFields, pos) == 16, "JScannerFields");

static JLinkedHashMapFields* lhmBody(void* m) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JLinkedHashMapFields* b = (JLinkedHashMapFields*)((JHeader*)m + 1);
  if (!b->map) {
    b->map = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(b->map, 16);
  }
  return b;
}
static void jvmLhmInit(void* m, int32_t cap) {
  JLinkedHashMapFields* b = (JLinkedHashMapFields*)((JHeader*)m + 1);
  b->map = jvmNewObjRaw(gRt->clsHashMap);
  jvmHmInit(b->map, cap > 0 ? cap : 16);
  b->head = b->tail = nullptr;
}
static void* jvmLhmPut(void* m, void* k, void* v) {
  JLinkedHashMapFields* b = lhmBody(m);
  JHeader* node = (JHeader*)jvmHmGet(b->map, k);
  if (node) {
    JLinkedHashMapNodeFields* nf = (JLinkedHashMapNodeFields*)(node + 1);
    void* old = nf->val;
    nf->val = (JHeader*)v;
    return old;
  }
  node = jvmNewObjRaw(gRt->clsLinkedHashMapNode);
  JLinkedHashMapNodeFields* nf = (JLinkedHashMapNodeFields*)(node + 1);
  nf->key = (JHeader*)k;
  nf->val = (JHeader*)v;
  nf->prev = b->tail;
  nf->next = nullptr;
  if (b->tail)
    ((JLinkedHashMapNodeFields*)(b->tail + 1))->next = node;
  else
    b->head = node;
  b->tail = node;
  jvmHmPut(b->map, k, node);
  return nullptr;
}
static void* jvmLhmGet(void* m, void* k) {
  JHeader* node = (JHeader*)jvmHmGet(lhmBody(m)->map, k);
  return node ? (void*)((JLinkedHashMapNodeFields*)(node + 1))->val : nullptr;
}
static void* jvmLhmGetOrDefault(void* m, void* k, void* def) {
  JHeader* node = (JHeader*)jvmHmGet(lhmBody(m)->map, k);
  return node ? (void*)((JLinkedHashMapNodeFields*)(node + 1))->val : def;
}
static int32_t jvmLhmContainsKey(void* m, void* k) { return jvmHmContainsKey(lhmBody(m)->map, k); }
static void* jvmLhmRemove(void* m, void* k) {
  JLinkedHashMapFields* b = lhmBody(m);
  JHeader* node = (JHeader*)jvmHmRemove(b->map, k);
  if (!node)
    return nullptr;
  JLinkedHashMapNodeFields* nf = (JLinkedHashMapNodeFields*)(node + 1);
  if (nf->prev)
    ((JLinkedHashMapNodeFields*)(nf->prev + 1))->next = nf->next;
  else
    b->head = nf->next;
  if (nf->next)
    ((JLinkedHashMapNodeFields*)(nf->next + 1))->prev = nf->prev;
  else
    b->tail = nf->prev;
  return nf->val;
}
static int32_t jvmLhmSize(void* m) { return jvmHmSize(lhmBody(m)->map); }
static void jvmLhmClear(void* m) {
  JLinkedHashMapFields* b = lhmBody(m);
  jvmHmClear(b->map);
  b->head = b->tail = nullptr;
}
static void* jvmLhmExtractList(void* m, bool takeVals) {
  JLinkedHashMapFields* b = lhmBody(m);
  JHeader* list = jvmNewObjRaw(gRt->clsArrayList);
  jvmAlInit(list, jvmHmSize(b->map));
  for (JHeader* cur = b->head; cur;) {
    JLinkedHashMapNodeFields* nf = (JLinkedHashMapNodeFields*)(cur + 1);
    jvmAlAdd(list, takeVals ? nf->val : nf->key);
    cur = nf->next;
  }
  return list;
}

static JHeader* lhsMap(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JTreeSetFields* f = (JTreeSetFields*)((JHeader*)s + 1);
  if (!f->map) {
    f->map = jvmNewObjRaw(gRt->clsLinkedHashMap);
    jvmLhmInit(f->map, 16);
  }
  return f->map;
}
static int32_t jvmLhsAdd(void* s, void* e) {
  JHeader* m = lhsMap(s);
  int32_t prev = jvmLhmSize(m);
  jvmLhmPut(m, e, m);
  return jvmLhmSize(m) > prev ? 1 : 0;
}
static int32_t jvmLhsContains(void* s, void* e) { return jvmLhmContainsKey(lhsMap(s), e); }
static int32_t jvmLhsRemove(void* s, void* e) {
  JHeader* m = lhsMap(s);
  int32_t prev = jvmLhmSize(m);
  jvmLhmRemove(m, e);
  return jvmLhmSize(m) < prev ? 1 : 0;
}
static int32_t jvmLhsSize(void* s) { return jvmLhmSize(lhsMap(s)); }
static void jvmLhsClear(void* s) { jvmLhmClear(lhsMap(s)); }
static void* jvmLhsIterator(void* s) { return jvmAlIterator(jvmLhmExtractList(lhsMap(s), false)); }

static JHeader* tsMap(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JTreeSetFields* f = (JTreeSetFields*)((JHeader*)s + 1);
  if (!f->map)
    f->map = jvmNewObjRaw(gRt->clsTreeMap);
  return f->map;
}
static int32_t jvmTsAdd(void* s, void* e) {
  JHeader* m = tsMap(s);
  int32_t prev = tmBody(m)->size;
  jvmTmPut(m, e, m);
  return tmBody(m)->size > prev ? 1 : 0;
}
static int32_t jvmTsContains(void* s, void* e) { return tmFindNode(tsMap(s), e) ? 1 : 0; }
static int32_t jvmTsRemove(void* s, void* e) {
  JHeader* m = tsMap(s);
  int32_t prev = tmBody(m)->size;
  jvmTmRemove(m, e);
  return tmBody(m)->size < prev ? 1 : 0;
}
static int32_t jvmTsSize(void* s) { return tmBody(tsMap(s))->size; }
static void jvmTsClear(void* s) {
  JHeader* m = tsMap(s);
  tmBody(m)->root = nullptr;
  tmBody(m)->size = 0;
}
static void* jvmTsIterator(void* s) { return jvmAlIterator(jvmTmExtractList(tsMap(s), false)); }

// BitSet helpers
static JBitSetFields* bsBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JBitSetFields*)((JHeader*)p + 1);
}
static void bsEnsureWords(JBitSetFields* b, int32_t nWords) {
  int32_t cur = b->words ? b->words->len : 0;
  if (nWords <= cur)
    return;
  int32_t ncap = std::max(nWords, std::max(cur * 2, 1));
  JHeader* nw = (JHeader*)jvmNewArray(11, ncap);
  if (cur > 0)
    memcpy(nw + 1, b->words + 1, (size_t)cur * 8);
  b->words = nw;
}
static int32_t bsGet(void* p, int32_t idx) {
  if (idx < 0)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  JBitSetFields* b = bsBody(p);
  int32_t wi = idx >> 6;
  if (!b->words || wi >= b->words->len)
    return 0;
  return (((const uint64_t*)(b->words + 1))[wi] & (1ULL << (idx& 63))) ? 1 : 0;
}
static void bsSet(void* p, int32_t idx, bool val) {
  if (idx < 0)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  JBitSetFields* b = bsBody(p);
  int32_t wi = idx >> 6;
  if (val) {
    bsEnsureWords(b, wi + 1);
    ((uint64_t*)(b->words + 1))[wi] |= 1ULL << (idx & 63);
  } else if (b->words && wi < b->words->len) {
    ((uint64_t*)(b->words + 1))[wi] &= ~(1ULL << (idx & 63));
  }
}
static int32_t bsCardinality(void* p) {
  JBitSetFields* b = bsBody(p);
  if (!b->words)
    return 0;
  const uint64_t* w = (const uint64_t*)(b->words + 1);
  int32_t c = 0;
  for (int32_t i = 0; i < b->words->len; i++)
    c += __builtin_popcountll(w[i]);
  return c;
}
static int32_t bsLength(void* p) {
  JBitSetFields* b = bsBody(p);
  if (!b->words)
    return 0;
  const uint64_t* w = (const uint64_t*)(b->words + 1);
  for (int32_t i = b->words->len - 1; i >= 0; i--)
    if (w[i])
      return i * 64 + (64 - __builtin_clzll(w[i]));
  return 0;
}
static int32_t bsNextBit(void* p, int32_t from, bool wantSet) {
  if (from < 0)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(from));
  JBitSetFields* b = bsBody(p);
  int32_t nw = b->words ? b->words->len : 0;
  const uint64_t* w = b->words ? (const uint64_t*)(b->words + 1) : nullptr;
  int32_t wi = from >> 6;
  if (wi >= nw)
    return wantSet ? -1 : from;
  uint64_t cur = (wantSet ? w[wi] : ~w[wi]) & (~0ULL << (from & 63));
  while (true) {
    if (cur)
      return wi * 64 + __builtin_ctzll(cur);
    if (++wi >= nw)
      return wantSet ? -1 : nw * 64;
    cur = wantSet ? w[wi] : ~w[wi];
  }
}
static std::string bsToStdString(void* p) {
  std::string s = "{";
  bool first = true;
  for (int32_t i = bsNextBit(p, 0, true); i >= 0; i = bsNextBit(p, i + 1, true)) {
    if (!first)
      s += ", ";
    first = false;
    s += std::to_string(i);
  }
  s.push_back('}');
  return s;
}
static bool bsEquals(void* a, void* b) {
  int32_t la = bsLength(a), lb = bsLength(b);
  if (la != lb)
    return false;
  int32_t nw = (la + 63) >> 6;
  const uint64_t* wa = bsBody(a)->words ? (const uint64_t*)(bsBody(a)->words + 1) : nullptr;
  const uint64_t* wb = bsBody(b)->words ? (const uint64_t*)(bsBody(b)->words + 1) : nullptr;
  for (int32_t i = 0; i < nw; i++)
    if (wa[i] != wb[i])
      return false;
  return true;
}

// Base64 (RFC 4648)
static std::string base64EncodeBytes(const uint8_t* data, size_t n, bool isUrl, bool doPad) {
  static constexpr char kStd[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  static constexpr char kUrl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  const char* tbl = isUrl ? kUrl : kStd;
  std::string out;
  out.reserve(((n + 2) / 3) * 4);
  for (size_t i = 0; i < n; i += 3) {
    uint32_t b0 = data[i];
    uint32_t b1 = i + 1 < n ? data[i + 1] : 0;
    uint32_t b2 = i + 2 < n ? data[i + 2] : 0;
    uint32_t v = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    if (i + 1 < n)
      out.push_back(tbl[(v >> 6) & 63]);
    else if (doPad)
      out.push_back('=');
    if (i + 2 < n)
      out.push_back(tbl[v & 63]);
    else if (doPad)
      out.push_back('=');
  }
  return out;
}
static std::vector<uint8_t> base64DecodeBytes(const uint8_t* data, size_t n, bool isUrl) {
  auto decChar = [isUrl](uint8_t c) -> int {
    if (c >= 'A' && c <= 'Z')
      return c - 'A';
    if (c >= 'a' && c <= 'z')
      return c - 'a' + 26;
    if (c >= '0' && c <= '9')
      return c - '0' + 52;
    if (!isUrl && c == '+')
      return 62;
    if (!isUrl && c == '/')
      return 63;
    if (isUrl && c == '-')
      return 62;
    if (isUrl && c == '_')
      return 63;
    return -1;
  };
  std::vector<uint8_t> out;
  out.reserve((n * 3) / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (size_t i = 0; i < n; i++) {
    uint8_t c = data[i];
    if (c == '=')
      break;
    int v = decChar(c);
    if (v < 0)
      jvmThrowNew("java/lang/IllegalArgumentException", "Illegal base64 character");
    acc = (acc << 6) | (uint32_t)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back((uint8_t)((acc >> bits) & 0xffu));
    }
  }
  return out;
}

// Scanner helpers
static JScannerFields* scBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JScannerFields*)((JHeader*)p + 1);
}
static bool scIsDefaultWs(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
static bool scNextTokenBounds(JScannerFields* sc, int32_t& tokStart, int32_t& tokEnd, int32_t& nextPos) {
  if (!sc->src)
    return false;
  const char* s = jstrData(sc->src);
  int32_t n = sc->src->len;
  int32_t p = sc->pos;
  if (!sc->delim) {
    while (p < n && scIsDefaultWs(s[p]))
      p++;
    if (p >= n)
      return false;
    tokStart = p;
    while (p < n && !scIsDefaultWs(s[p]))
      p++;
    tokEnd = nextPos = p;
    return true;
  }
  // Custom regex delimiter
  std::string pat = jstrToStd(sc->delim);
  RxCompiler comp{pat, 0, {}, true};
  if (!comp.compile(0))
    jvmThrowNew("java/util/regex/PatternSyntaxException", pat);
  const RxProg& prog = comp.prog;
  std::vector<int32_t> slots((size_t)(prog.numGroups + 1) * 2, -1);
  // Skip leading delimiters
  while (p < n) {
    std::fill(slots.begin(), slots.end(), -1);
    if (rxMatchAt(prog, s, (size_t)n, (size_t)p, false, slots) && slots[1] > p)
      p = slots[1];
    else
      break;
  }
  if (p >= n)
    return false;
  tokStart = p;
  for (int32_t i = p; i < n; i++) {
    std::fill(slots.begin(), slots.end(), -1);
    if (rxMatchAt(prog, s, (size_t)n, (size_t)i, false, slots) && slots[1] > i) {
      tokEnd = i;
      nextPos = slots[1];
      return true;
    }
  }
  tokEnd = nextPos = n;
  return true;
}

// --- java/math/BigDecimal (built on VmBigInt + scale) ---

struct JBigDecFields {
  JHeader* intVal;
  int32_t scale;
};
static_assert(offsetof(JBigDecFields, intVal) == 0 && offsetof(JBigDecFields, scale) == 8, "JBigDecFields");

static JBigDecFields* bdBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JBigDecFields*)((JHeader*)p + 1);
}
static VmBigInt bdPow10(int32_t n) {
  return n <= 0 ? VmBigInt::fromI64(1) : VmBigInt::pow(VmBigInt::fromI64(10), (uint64_t)n);
}
static JHeader* bdMake(const VmBigInt& iv, int32_t scale) {
  JHeader* h = jvmNewObjRaw(gRt->clsBigDecimal);
  JBigDecFields* b = (JBigDecFields*)(h + 1);
  b->intVal = biFromVm(iv);
  b->scale = scale;
  return h;
}
static VmBigInt bdUnscaled(void* p) {
  JBigDecFields* b = bdBody(p);
  return b->intVal ? biToVm(b->intVal) : VmBigInt{};
}
static void bdInitFromString(void* obj, const std::string& raw) {
  if (raw.empty())
    jvmThrowNew("java/lang/NumberFormatException", "empty BigDecimal");
  size_t i = 0;
  bool neg = false;
  if (raw[i] == '+' || raw[i] == '-') {
    neg = raw[i] == '-';
    i++;
  }
  std::string digits;
  int32_t scale = 0;
  bool seenDot = false, seenDigit = false;
  while (i < raw.size() && raw[i] != 'e' && raw[i] != 'E') {
    if (raw[i] == '.') {
      if (seenDot)
        jvmThrowNew("java/lang/NumberFormatException", raw);
      seenDot = true;
    } else if (raw[i] >= '0' && raw[i] <= '9') {
      digits.push_back(raw[i]);
      seenDigit = true;
      if (seenDot)
        scale++;
    } else {
      jvmThrowNew("java/lang/NumberFormatException", raw);
    }
    i++;
  }
  if (!seenDigit)
    jvmThrowNew("java/lang/NumberFormatException", raw);
  if (i < raw.size() && (raw[i] == 'e' || raw[i] == 'E')) {
    i++;
    char* end = nullptr;
    long exp = strtol(raw.c_str() + i, &end, 10);
    if (end == raw.c_str() + i || *end != '\0')
      jvmThrowNew("java/lang/NumberFormatException", raw);
    scale -= (int32_t)exp;
  }
  bool ok = true;
  VmBigInt iv = VmBigInt::fromStr((neg ? "-" : "") + digits, 10, &ok);
  if (!ok)
    jvmThrowNew("java/lang/NumberFormatException", raw);
  JBigDecFields* b = bdBody(obj);
  b->intVal = biFromVm(iv);
  b->scale = scale;
}
static VmBigInt bdDivRound(const VmBigInt& num, const VmBigInt& den, int32_t rm) {
  VmBigInt q, r;
  if (!VmBigInt::divMod(num, den, q, r))
    jvmThrowNew("java/lang/ArithmeticException", "Division by zero");
  if (r.isZero())
    return q;
  if (rm == 7)  // UNNECESSARY
    jvmThrowNew("java/lang/ArithmeticException", "Rounding necessary");
  bool resNeg = (num.neg != den.neg);
  bool inc = false;
  if (rm == 0)  // UP
    inc = true;
  else if (rm == 1)  // DOWN
    inc = false;
  else if (rm == 2)  // CEILING
    inc = !resNeg;
  else if (rm == 3)  // FLOOR
    inc = resNeg;
  else {
    VmBigInt r2 = VmBigInt::mul(VmBigInt::abs(r), VmBigInt::fromI64(2));
    int cmp = VmBigInt::cmp(r2, VmBigInt::abs(den));
    if (cmp > 0)
      inc = true;
    else if (cmp == 0) {
      if (rm == 4)  // HALF_UP
        inc = true;
      else if (rm == 5)  // HALF_DOWN
        inc = false;
      else if (rm == 6)  // HALF_EVEN
        inc = (!q.d.empty() && (q.d[0] & 1u) != 0);
    }
  }
  if (inc) {
    VmBigInt one = VmBigInt::fromI64(1);
    if (resNeg) {
      q = VmBigInt::sub(q, one);
      if (!q.isZero())
        q.neg = true;
    } else {
      q = VmBigInt::add(q, one);
    }
  }
  return q;
}
static JHeader* bdSetScale(void* p, int32_t newScale, int32_t rm) {
  JBigDecFields* b = bdBody(p);
  VmBigInt u = bdUnscaled(p);
  if (newScale == b->scale)
    return (JHeader*)p;
  if (newScale > b->scale)
    return bdMake(VmBigInt::mul(u, bdPow10(newScale - b->scale)), newScale);
  return bdMake(bdDivRound(u, bdPow10(b->scale - newScale), rm), newScale);
}
static JHeader* bdAddSub(void* a, void* b, bool isSub) {
  JBigDecFields *ba = bdBody(a), *bb = bdBody(b);
  VmBigInt ua = bdUnscaled(a), ub = bdUnscaled(b);
  int32_t sc = std::max(ba->scale, bb->scale);
  if (ba->scale < sc)
    ua = VmBigInt::mul(ua, bdPow10(sc - ba->scale));
  if (bb->scale < sc)
    ub = VmBigInt::mul(ub, bdPow10(sc - bb->scale));
  return bdMake(isSub ? VmBigInt::sub(ua, ub) : VmBigInt::add(ua, ub), sc);
}
static JHeader* bdDivide(void* a, void* b, int32_t targetScale, int32_t rm) {
  JBigDecFields *ba = bdBody(a), *bb = bdBody(b);
  VmBigInt ua = bdUnscaled(a), ub = bdUnscaled(b);
  int32_t diff = targetScale - (ba->scale - bb->scale);
  if (diff > 0)
    ua = VmBigInt::mul(ua, bdPow10(diff));
  else if (diff < 0)
    ub = VmBigInt::mul(ub, bdPow10(-diff));
  return bdMake(bdDivRound(ua, ub, rm), targetScale);
}
static int32_t jvmBigDecCompareTo(void* a, void* b) {
  JBigDecFields *ba = bdBody(a), *bb = bdBody(b);
  VmBigInt ua = bdUnscaled(a), ub = bdUnscaled(b);
  int32_t sc = std::max(ba->scale, bb->scale);
  if (ba->scale < sc)
    ua = VmBigInt::mul(ua, bdPow10(sc - ba->scale));
  if (bb->scale < sc)
    ub = VmBigInt::mul(ub, bdPow10(sc - bb->scale));
  return VmBigInt::cmp(ua, ub);
}
static std::string jvmBigDecToPlainString(void* p) {
  JBigDecFields* b = bdBody(p);
  VmBigInt u = bdUnscaled(p);
  bool neg = u.neg;
  u.neg = false;
  std::string s = u.toStr(10);
  if (b->scale == 0)
    return (neg && !u.isZero() ? "-" : "") + s;
  if (b->scale < 0) {
    if (!u.isZero())
      s.append((size_t)(-b->scale), '0');
    return (neg && !u.isZero() ? "-" : "") + s;
  }
  if ((int32_t)s.size() <= b->scale)
    s = "0." + std::string((size_t)(b->scale - (int32_t)s.size()), '0') + s;
  else
    s.insert(s.size() - (size_t)b->scale, 1, '.');
  return (neg && !u.isZero() ? "-" : "") + s;
}
static std::string jvmBigDecToString(void* p) {
  JBigDecFields* b = bdBody(p);
  VmBigInt u = bdUnscaled(p);
  bool neg = u.neg;
  u.neg = false;
  std::string d = u.toStr(10);
  int64_t adj = -(int64_t)b->scale + ((int64_t)d.size() - 1);
  if (b->scale >= 0 && adj >= -6)
    return jvmBigDecToPlainString(p);
  std::string out = (neg && !u.isZero() ? "-" : "");
  out.push_back(d[0]);
  if (d.size() > 1) {
    out.push_back('.');
    out.append(d.substr(1));
  }
  if (adj != 0) {
    out.push_back('E');
    if (adj > 0)
      out.push_back('+');
    out += std::to_string((long long)adj);
  }
  return out;
}
static double jvmBigDecDoubleValue(void* p) {
  std::string s = jvmBigDecToString(p);
  return strtod(s.c_str(), nullptr);
}
static int64_t jvmBigDecLongValue(void* p) {
  JHeader* scaled = bdSetScale(p, 0, 1);  // DOWN (truncate toward zero)
  return bdUnscaled(scaled).toI64();
}

// --- java/util/zip (CRC32, Adler32, GZIPInputStream, GZIPOutputStream) ---

static uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t n) {
  static const std::array<uint32_t, 256> kTbl = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int k = 0; k < 8; k++)
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  uint32_t c = ~crc;
  for (size_t i = 0; i < n; i++)
    c = kTbl[(c ^ data[i]) & 0xffu] ^ (c >> 8);
  return ~c;
}
static uint32_t adler32Update(uint32_t adler, const uint8_t* data, size_t n) {
  uint32_t s1 = adler & 0xffffu, s2 = (adler >> 16) & 0xffffu;
  for (size_t i = 0; i < n; i++) {
    s1 = (s1 + data[i]) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  return (s2 << 16) | s1;
}

struct JGzipInFields {
  JHeader* buf;
  JHeader* in;
  int32_t pos;
  int32_t count;
};
struct JGzipOutFields {
  JHeader* buf;
  JHeader* out;
  int32_t count;
  uint8_t finished;
};
static_assert(offsetof(JGzipInFields, pos) == 16 && offsetof(JGzipOutFields, count) == 16, "JGzip");

static void jvmGzipInInit(void* gz, void* inStream) {
  if (!inStream)
    jvmThrowNew("java/lang/NullPointerException", "");
  JGzipInFields* g = (JGzipInFields*)((JHeader*)gz + 1);
  g->in = (JHeader*)inStream;
  std::vector<uint8_t> raw;
  int32_t ch;
  while ((ch = jvmStreamReadByte(inStream)) >= 0)
    raw.push_back((uint8_t)ch);
  if (raw.size() < 18 || raw[0] != 0x1f || raw[1] != 0x8b || raw[2] != 8)
    jvmThrowNew("java/io/IOException", "Not in GZIP format");
  uint8_t flg = raw[3];
  size_t pos = 10;
  if (flg & 4) {
    if (pos + 2 > raw.size())
      jvmThrowNew("java/io/IOException", "Truncated GZIP FEXTRA");
    uint16_t xlen = rdLE16(raw.data() + pos);
    pos += 2 + xlen;
  }
  if (flg & 8) {
    while (pos < raw.size() && raw[pos] != 0)
      pos++;
    pos++;
  }
  if (flg & 16) {
    while (pos < raw.size() && raw[pos] != 0)
      pos++;
    pos++;
  }
  if (flg & 2)
    pos += 2;
  if (pos + 8 > raw.size())
    jvmThrowNew("java/io/IOException", "Truncated GZIP stream");
  std::vector<uint8_t> plain;
  if (!inflateRaw(raw.data() + pos, raw.size() - pos - 8, plain))
    jvmThrowNew("java/io/IOException", "Corrupt GZIP DEFLATE data");
  uint32_t wantCrc = rdLE32(raw.data() + raw.size() - 8);
  uint32_t wantSize = rdLE32(raw.data() + raw.size() - 4);
  if (crc32Update(0, plain.data(), plain.size()) != wantCrc || (uint32_t)plain.size() != wantSize)
    jvmThrowNew("java/io/IOException", "GZIP CRC32/size mismatch");
  g->buf = (JHeader*)jvmNewArray(8, (int32_t)plain.size());
  if (!plain.empty())
    memcpy(g->buf + 1, plain.data(), plain.size());
  g->pos = 0;
  g->count = (int32_t)plain.size();
}
static int32_t jvmGzipReadByte(void* s) {
  JGzipInFields* g = (JGzipInFields*)((JHeader*)s + 1);
  if (!g->buf || g->pos >= g->count)
    return -1;
  return ((const uint8_t*)(g->buf + 1))[g->pos++];
}
static int32_t jvmGzipReadBuf(void* s, uint8_t* dst, int32_t len) {
  JGzipInFields* g = (JGzipInFields*)((JHeader*)s + 1);
  if (!g->buf || g->pos >= g->count)
    return -1;
  int32_t n = std::min(len, g->count - g->pos);
  memcpy(dst, (const uint8_t*)(g->buf + 1) + g->pos, (size_t)n);
  g->pos += n;
  return n;
}

// RFC 1951 fixed-Huffman + LZ77 DEFLATE encoder for GZIPOutputStream
static void deflateFixed(const uint8_t* src, size_t n, std::vector<uint8_t>& out) {
  uint32_t bitBuf = 0;
  int bitCnt = 0;
  auto putBits = [&](uint32_t v, int nb) {
    bitBuf |= v << bitCnt;
    bitCnt += nb;
    while (bitCnt >= 8) {
      out.push_back((uint8_t)(bitBuf & 0xffu));
      bitBuf >>= 8;
      bitCnt -= 8;
    }
  };
  auto putHuff = [&](uint32_t code, int nb) {
    uint32_t rev = 0;
    for (int i = 0; i < nb; i++)
      rev = (rev << 1) | ((code >> i) & 1u);
    putBits(rev, nb);
  };
  auto emitLit = [&](int sym) {
    if (sym <= 143)
      putHuff((uint32_t)(48 + sym), 8);
    else if (sym <= 255)
      putHuff((uint32_t)(400 + (sym - 144)), 9);
    else if (sym <= 279)
      putHuff((uint32_t)(sym - 256), 7);
    else
      putHuff((uint32_t)(192 + (sym - 280)), 8);
  };
  static constexpr uint16_t kLB[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr uint8_t kLE[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static constexpr uint16_t kDB[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr uint8_t kDE[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

  putBits(1, 1);  // BFINAL = 1
  putBits(1, 2);  // BTYPE = 01 (fixed Huffman)
  std::vector<int32_t> head(4096, -1);
  for (size_t i = 0; i < n;) {
    size_t bestLen = 0, bestDist = 0;
    if (i + 3 <= n) {
      uint32_t h = (((uint32_t)src[i] << 8) ^ ((uint32_t)src[i + 1] << 4) ^ src[i + 2]) & 4095u;
      int32_t prev = head[h];
      head[h] = (int32_t)i;
      if (prev >= 0 && i - (size_t)prev <= 32768) {
        size_t maxL = std::min<size_t>(258, n - i);
        size_t l = 0;
        while (l < maxL && src[(size_t)prev + l] == src[i + l])
          l++;
        if (l >= 3) {
          bestLen = l;
          bestDist = i - (size_t)prev;
        }
      }
    }
    if (bestLen >= 3) {
      int li = 28;
      while (li > 0 && kLB[li] > bestLen)
        li--;
      emitLit(257 + li);
      if (kLE[li])
        putBits((uint32_t)(bestLen - kLB[li]), kLE[li]);
      int di = 29;
      while (di > 0 && kDB[di] > bestDist)
        di--;
      putHuff((uint32_t)di, 5);
      if (kDE[di])
        putBits((uint32_t)(bestDist - kDB[di]), kDE[di]);
      i += bestLen;
    } else {
      emitLit(src[i++]);
    }
  }
  emitLit(256);
  if (bitCnt > 0)
    out.push_back((uint8_t)(bitBuf & 0xffu));
}

static void jvmGzipWriteBytes(void* s, const uint8_t* data, size_t len) {
  JGzipOutFields* g = (JGzipOutFields*)((JHeader*)s + 1);
  if (!len)
    return;
  int32_t need = g->count + (int32_t)len;
  int32_t cap = g->buf ? g->buf->len : 0;
  if (need > cap) {
    int32_t ncap = std::max(std::max(cap * 2, 64), need);
    JHeader* nb = (JHeader*)jvmNewArray(8, ncap);
    if (g->buf && g->count > 0)
      memcpy(nb + 1, g->buf + 1, (size_t)g->count);
    g->buf = nb;
  }
  memcpy((uint8_t*)(g->buf + 1) + g->count, data, len);
  g->count += (int32_t)len;
}
static void jvmGzipFinish(void* s) {
  JGzipOutFields* g = (JGzipOutFields*)((JHeader*)s + 1);
  if (g->finished)
    return;
  g->finished = 1;
  const uint8_t* raw = g->buf ? (const uint8_t*)(g->buf + 1) : nullptr;
  size_t n = (size_t)g->count;
  std::vector<uint8_t> out = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff};
  deflateFixed(raw, n, out);
  uint32_t crc = crc32Update(0, raw, n);
  uint32_t isz = (uint32_t)n;
  for (int i = 0; i < 4; i++)
    out.push_back((uint8_t)((crc >> (8 * i)) & 0xffu));
  for (int i = 0; i < 4; i++)
    out.push_back((uint8_t)((isz >> (8 * i)) & 0xffu));
  if (g->out)
    jvmStreamWriteBytes(g->out, out.data(), out.size());
}

// --- java/util/stream (Stream, IntStream, LongStream, DoubleStream, Collectors, SummaryStatistics) ---

enum StreamOp : int32_t {
  SOP_EMPTY = 0,
  SOP_ARR_REF,
  SOP_ARR_INT,
  SOP_ARR_LONG,
  SOP_ARR_DBL,
  SOP_RANGE_INT,
  SOP_RANGE_LONG,
  SOP_ITERATE,
  SOP_GENERATE,
  SOP_CONCAT,
  SOP_FILTER,
  SOP_MAP,
  SOP_FLATMAP,
  SOP_DISTINCT,
  SOP_SORTED,
  SOP_PEEK,
  SOP_LIMIT,
  SOP_SKIP,
  SOP_MAP_TO_INT,
  SOP_MAP_TO_LONG,
  SOP_MAP_TO_DBL,
  SOP_MAP_TO_OBJ,
  SOP_BOXED,
  SOP_AS_LONG,
  SOP_AS_DBL,
};

enum StreamElemKind : int32_t {
  SE_REF = 0,
  SE_INT = 1,
  SE_LONG = 2,
  SE_DBL = 3,
};

struct JStreamFields {
  JHeader* prev;
  JHeader* srcObj;
  JHeader* fn1;
  JHeader* fn2;
  int64_t param1;
  int64_t param2;
  int32_t opKind;
  int32_t elemKind;
};
struct JCollectorFields {
  JHeader* fn1;
  JHeader* fn2;
  JHeader* fn3;
  JHeader* downstream;
  JHeader* delim;
  JHeader* prefix;
  JHeader* suffix;
  int32_t kind;
};
struct JIntSummaryFields {
  int64_t count;
  int64_t sum;
  int32_t min;
  int32_t max;
};
struct JLongSummaryFields {
  int64_t count;
  int64_t sum;
  int64_t min;
  int64_t max;
};
struct JDoubleSummaryFields {
  int64_t count;
  double sum;
  double min;
  double max;
};
struct JOptIntFields {
  int32_t value;
  uint8_t present;
};
struct JOptLongFields {
  int64_t value;
  uint8_t present;
};
struct JOptDoubleFields {
  double value;
  uint8_t present;
};
struct JMapEntryFields {
  JHeader* key;
  JHeader* val;
};
static_assert(offsetof(JStreamFields, elemKind) == 52 && offsetof(JCollectorFields, kind) == 56, "Stream/Collector");
static_assert(offsetof(JIntSummaryFields, max) == 20 && offsetof(JDoubleSummaryFields, max) == 24, "SummaryStats");
static_assert(offsetof(JOptIntFields, present) == 4 && offsetof(JOptDoubleFields, present) == 8, "OptPrim");

static JClass* streamClassForKind(int32_t ek) {
  return ek == SE_INT ? gRt->clsIntStream : ek == SE_LONG ? gRt->clsLongStream
                                        : ek == SE_DBL    ? gRt->clsDoubleStream
                                                          : gRt->clsStream;
}
static JHeader* makeStream(int32_t op, int32_t ek, JHeader* prev = nullptr, JHeader* src = nullptr,
                           JHeader* fn1 = nullptr, JHeader* fn2 = nullptr, int64_t p1 = 0, int64_t p2 = 0) {
  JHeader* h = jvmNewObjRaw(streamClassForKind(ek));
  JStreamFields* f = (JStreamFields*)(h + 1);
  f->prev = prev;
  f->srcObj = src;
  f->fn1 = fn1;
  f->fn2 = fn2;
  f->param1 = p1;
  f->param2 = p2;
  f->opKind = op;
  f->elemKind = ek;
  return h;
}
static JHeader* jvmStreamFromRefArray(JHeader* arr) {
  return makeStream(SOP_ARR_REF, SE_REF, nullptr, arr, nullptr, nullptr, 0, arr ? arr->len : 0);
}
static JHeader* makeOptRef(void* val) {
  JHeader* o = jvmNewObjRaw(gRt->clsOptional);
  memcpy(o + 1, &val, sizeof(val));
  return o;
}
static JHeader* makeOptInt(bool pres, int32_t v) {
  JHeader* o = jvmNewObjRaw(gRt->clsOptionalInt);
  JOptIntFields* f = (JOptIntFields*)(o + 1);
  f->value = v;
  f->present = pres ? 1 : 0;
  return o;
}
static JHeader* makeOptLong(bool pres, int64_t v) {
  JHeader* o = jvmNewObjRaw(gRt->clsOptionalLong);
  JOptLongFields* f = (JOptLongFields*)(o + 1);
  f->value = v;
  f->present = pres ? 1 : 0;
  return o;
}
static JHeader* makeOptDouble(bool pres, double v) {
  JHeader* o = jvmNewObjRaw(gRt->clsOptionalDouble);
  JOptDoubleFields* f = (JOptDoubleFields*)(o + 1);
  f->value = v;
  f->present = pres ? 1 : 0;
  return o;
}
static JHeader* makeMapEntry(void* k, void* v) {
  JHeader* e = jvmNewObjRaw(gRt->clsMapEntry);
  JMapEntryFields* f = (JMapEntryFields*)(e + 1);
  f->key = (JHeader*)k;
  f->val = (JHeader*)v;
  return e;
}

// Functional-interface call helpers for Stream/Collections/Concurrent
static uint64_t callFn1(void* fn, const char* mn, const char* md, uint64_t a1) {
  uint64_t args[2] = {(uint64_t)(uintptr_t)fn, a1};
  return jvmInvokeVirtualRaw(fn, mn, md, args, 2);
}
static uint64_t callFn2(void* fn, const char* mn, const char* md, uint64_t a1, uint64_t a2) {
  uint64_t args[3] = {(uint64_t)(uintptr_t)fn, a1, a2};
  return jvmInvokeVirtualRaw(fn, mn, md, args, 3);
}
static uint64_t callFn0(void* fn, const char* mn, const char* md) {
  uint64_t a0 = (uint64_t)(uintptr_t)fn;
  return jvmInvokeVirtualRaw(fn, mn, md, &a0, 1);
}

// Lazy push-pipeline evaluator with short-circuiting (return false to stop).
__attribute__((noinline)) static bool evalStreamPipelineRaw(JHeader* streamObj, bool (*sink)(void*, JVal), void* sinkCtx) {
  std::vector<JStreamFields*> stages;
  for (JHeader* cur = streamObj; cur;) {
    JStreamFields* f = (JStreamFields*)(cur + 1);
    stages.push_back(f);
    cur = f->prev;
  }
  std::reverse(stages.begin(), stages.end());
  size_t nStages = stages.size();

  struct StageState {
    int64_t count = 0;
    std::vector<JVal> buf;
    std::unordered_set<uint64_t> seenPrim;
    std::vector<void*> seenRef;
  };
  std::vector<StageState> st(nStages);

  auto emit = [&](auto&& self, size_t idx, JVal v) -> bool {
    if (idx >= nStages)
      return sink(sinkCtx, v);
    JStreamFields* f = stages[idx];
    StageState& s = st[idx];
    int32_t inKind = idx > 0 ? stages[idx - 1]->elemKind : f->elemKind;
    switch (f->opKind) {
    case SOP_FILTER: {
      bool pass = false;
      if (inKind == SE_INT)
        pass = callFn1(f->fn1, "test", "(I)Z", v.u) != 0;
      else if (inKind == SE_LONG)
        pass = callFn1(f->fn1, "test", "(J)Z", v.u) != 0;
      else if (inKind == SE_DBL)
        pass = callFn1(f->fn1, "test", "(D)Z", v.u) != 0;
      else
        pass = callFn1(f->fn1, "test", "(Ljava/lang/Object;)Z", v.u) != 0;
      return pass ? self(self, idx + 1, v) : true;
    }
    case SOP_MAP: {
      JVal nv;
      if (inKind == SE_INT)
        nv = JVal::ofInt((int32_t)callFn1(f->fn1, "applyAsInt", "(I)I", v.u));
      else if (inKind == SE_LONG)
        nv = JVal::ofLong((int64_t)callFn1(f->fn1, "applyAsLong", "(J)J", v.u));
      else if (inKind == SE_DBL)
        nv = JVal{callFn1(f->fn1, "applyAsDouble", "(D)D", v.u), JT_DOUBLE};
      else
        nv = JVal::ofRef((void*)(uintptr_t)callFn1(f->fn1, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", v.u));
      return self(self, idx + 1, nv);
    }
    case SOP_MAP_TO_INT: {
      int32_t r = inKind == SE_LONG  ? (int32_t)callFn1(f->fn1, "applyAsInt", "(J)I", v.u)
                  : inKind == SE_DBL ? (int32_t)callFn1(f->fn1, "applyAsInt", "(D)I", v.u)
                                     : (int32_t)callFn1(f->fn1, "applyAsInt", "(Ljava/lang/Object;)I", v.u);
      return self(self, idx + 1, JVal::ofInt(r));
    }
    case SOP_MAP_TO_LONG: {
      int64_t r = inKind == SE_INT   ? (int64_t)callFn1(f->fn1, "applyAsLong", "(I)J", v.u)
                  : inKind == SE_DBL ? (int64_t)callFn1(f->fn1, "applyAsLong", "(D)J", v.u)
                                     : (int64_t)callFn1(f->fn1, "applyAsLong", "(Ljava/lang/Object;)J", v.u);
      return self(self, idx + 1, JVal::ofLong(r));
    }
    case SOP_MAP_TO_DBL: {
      uint64_t r = inKind == SE_INT    ? callFn1(f->fn1, "applyAsDouble", "(I)D", v.u)
                   : inKind == SE_LONG ? callFn1(f->fn1, "applyAsDouble", "(J)D", v.u)
                                       : callFn1(f->fn1, "applyAsDouble", "(Ljava/lang/Object;)D", v.u);
      return self(self, idx + 1, JVal{r, JT_DOUBLE});
    }
    case SOP_MAP_TO_OBJ: {
      void* r = inKind == SE_INT    ? (void*)(uintptr_t)callFn1(f->fn1, "apply", "(I)Ljava/lang/Object;", v.u)
                : inKind == SE_LONG ? (void*)(uintptr_t)callFn1(f->fn1, "apply", "(J)Ljava/lang/Object;", v.u)
                                    : (void*)(uintptr_t)callFn1(f->fn1, "apply", "(D)Ljava/lang/Object;", v.u);
      return self(self, idx + 1, JVal::ofRef(r));
    }
    case SOP_BOXED: {
      void* b = inKind == SE_INT    ? jvmBoxInt(v.i())
                : inKind == SE_LONG ? jvmBoxLong(v.l())
                                    : jvmBoxDouble(v.d());
      return self(self, idx + 1, JVal::ofRef(b));
    }
    case SOP_AS_LONG:
      return self(self, idx + 1, JVal::ofLong((int64_t)v.i()));
    case SOP_AS_DBL:
      return self(self, idx + 1, JVal::ofDouble(inKind == SE_INT ? (double)v.i() : (double)v.l()));
    case SOP_PEEK: {
      if (inKind == SE_INT)
        callFn1(f->fn1, "accept", "(I)V", v.u);
      else if (inKind == SE_LONG)
        callFn1(f->fn1, "accept", "(J)V", v.u);
      else if (inKind == SE_DBL)
        callFn1(f->fn1, "accept", "(D)V", v.u);
      else
        callFn1(f->fn1, "accept", "(Ljava/lang/Object;)V", v.u);
      return self(self, idx + 1, v);
    }
    case SOP_SKIP:
      if (s.count < f->param1) {
        s.count++;
        return true;
      }
      return self(self, idx + 1, v);
    case SOP_LIMIT:
      if (s.count >= f->param1)
        return false;
      s.count++;
      if (!self(self, idx + 1, v))
        return false;
      return s.count < f->param1;
    case SOP_DISTINCT:
      if (inKind == SE_REF) {
        for (void* e : s.seenRef)
          if (e == v.p() || (e && v.p() && jvmObjectEquals(e, v.p())))
            return true;
        s.seenRef.push_back(v.p());
      } else {
        if (!s.seenPrim.insert(v.u).second)
          return true;
      }
      return self(self, idx + 1, v);
    case SOP_SORTED:
      s.buf.push_back(v);
      return true;
    case SOP_FLATMAP: {
      JHeader* sub = nullptr;
      if (inKind == SE_INT)
        sub = (JHeader*)(uintptr_t)callFn1(f->fn1, "apply", "(I)Ljava/lang/Object;", v.u);
      else if (inKind == SE_LONG)
        sub = (JHeader*)(uintptr_t)callFn1(f->fn1, "apply", "(J)Ljava/lang/Object;", v.u);
      else if (inKind == SE_DBL)
        sub = (JHeader*)(uintptr_t)callFn1(f->fn1, "apply", "(D)Ljava/lang/Object;", v.u);
      else
        sub = (JHeader*)(uintptr_t)callFn1(f->fn1, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", v.u);
      if (!sub)
        return true;
      struct SubCtx {
        decltype(self)& fn;
        size_t nextIdx;
      } sctx{self, idx + 1};
      return evalStreamPipelineRaw(
          sub,
          [](void* p, JVal sv) -> bool {
            auto* c = (SubCtx*)p;
            return c->fn(c->fn, c->nextIdx, sv);
          },
          &sctx);
    }
    default:
      return self(self, idx + 1, v);
    }
  };

  // Pre-check limit(0) right after source
  bool ok = true;
  JStreamFields* src = stages[0];
  switch (src->opKind) {
  case SOP_EMPTY:
    break;
  case SOP_ARR_REF:
    if (src->srcObj) {
      JHeader** el = (JHeader**)(src->srcObj + 1);
      int64_t lo = std::max<int64_t>(0, src->param1), hi = std::min<int64_t>(src->srcObj->len, src->param2);
      for (int64_t i = lo; i < hi && ok; i++)
        ok = emit(emit, 1, JVal::ofRef(el[i]));
    }
    break;
  case SOP_ARR_INT:
    if (src->srcObj) {
      const int32_t* el = (const int32_t*)(src->srcObj + 1);
      int64_t lo = std::max<int64_t>(0, src->param1), hi = std::min<int64_t>(src->srcObj->len, src->param2);
      for (int64_t i = lo; i < hi && ok; i++)
        ok = emit(emit, 1, JVal::ofInt(el[i]));
    }
    break;
  case SOP_ARR_LONG:
    if (src->srcObj) {
      const int64_t* el = (const int64_t*)(src->srcObj + 1);
      int64_t lo = std::max<int64_t>(0, src->param1), hi = std::min<int64_t>(src->srcObj->len, src->param2);
      for (int64_t i = lo; i < hi && ok; i++)
        ok = emit(emit, 1, JVal::ofLong(el[i]));
    }
    break;
  case SOP_ARR_DBL:
    if (src->srcObj) {
      const double* el = (const double*)(src->srcObj + 1);
      int64_t lo = std::max<int64_t>(0, src->param1), hi = std::min<int64_t>(src->srcObj->len, src->param2);
      for (int64_t i = lo; i < hi && ok; i++)
        ok = emit(emit, 1, JVal::ofDouble(el[i]));
    }
    break;
  case SOP_RANGE_INT:
    for (int64_t i = src->param1; i < src->param2 && ok; i++)
      ok = emit(emit, 1, JVal::ofInt((int32_t)i));
    break;
  case SOP_RANGE_LONG: {
    bool incl = src->fn1 != nullptr;
    for (int64_t i = src->param1; (incl ? i <= src->param2 : i < src->param2) && ok; i++) {
      ok = emit(emit, 1, JVal::ofLong(i));
      if (i == INT64_MAX)
        break;
    }
    break;
  }
  case SOP_ITERATE: {
    JVal cur = src->elemKind == SE_INT    ? JVal::ofInt((int32_t)src->param1)
               : src->elemKind == SE_LONG ? JVal::ofLong(src->param1)
               : src->elemKind == SE_DBL  ? JVal{(uint64_t)src->param1, JT_DOUBLE}
                                          : JVal::ofRef(src->srcObj);
    bool hasPred = (src->fn2 != nullptr);
    void* nextFn = hasPred ? src->fn2 : src->fn1;
    // Check if immediate limit(0)
    bool zeroLim = false;
    for (size_t k = 1; k < nStages; k++)
      if (stages[k]->opKind == SOP_LIMIT && stages[k]->param1 <= 0)
        zeroLim = true;
    while (ok && !zeroLim) {
      if (hasPred) {
        bool keep = src->elemKind == SE_INT    ? callFn1(src->fn1, "test", "(I)Z", cur.u) != 0
                    : src->elemKind == SE_LONG ? callFn1(src->fn1, "test", "(J)Z", cur.u) != 0
                    : src->elemKind == SE_DBL  ? callFn1(src->fn1, "test", "(D)Z", cur.u) != 0
                                               : callFn1(src->fn1, "test", "(Ljava/lang/Object;)Z", cur.u) != 0;
        if (!keep)
          break;
      }
      ok = emit(emit, 1, cur);
      if (!ok)
        break;
      if (src->elemKind == SE_INT)
        cur = JVal::ofInt((int32_t)callFn1(nextFn, "applyAsInt", "(I)I", cur.u));
      else if (src->elemKind == SE_LONG)
        cur = JVal::ofLong((int64_t)callFn1(nextFn, "applyAsLong", "(J)J", cur.u));
      else if (src->elemKind == SE_DBL)
        cur = JVal{callFn1(nextFn, "applyAsDouble", "(D)D", cur.u), JT_DOUBLE};
      else
        cur = JVal::ofRef((void*)(uintptr_t)callFn1(nextFn, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", cur.u));
    }
    break;
  }
  case SOP_GENERATE: {
    bool zeroLim = false;
    for (size_t k = 1; k < nStages; k++)
      if (stages[k]->opKind == SOP_LIMIT && stages[k]->param1 <= 0)
        zeroLim = true;
    while (ok && !zeroLim) {
      JVal cur = src->elemKind == SE_INT    ? JVal::ofInt((int32_t)callFn0(src->fn1, "getAsInt", "()I"))
                 : src->elemKind == SE_LONG ? JVal::ofLong((int64_t)callFn0(src->fn1, "getAsLong", "()J"))
                 : src->elemKind == SE_DBL  ? JVal{callFn0(src->fn1, "getAsDouble", "()D"), JT_DOUBLE}
                                            : JVal::ofRef((void*)(uintptr_t)callFn0(src->fn1, "get", "()Ljava/lang/Object;"));
      ok = emit(emit, 1, cur);
    }
    break;
  }
  case SOP_CONCAT: {
    struct CCtx {
      decltype(emit)& fn;
    } cctx{emit};
    auto cb = [](void* p, JVal v) -> bool {
      auto* c = (CCtx*)p;
      return c->fn(c->fn, 1, v);
    };
    if (src->fn1)
      ok = evalStreamPipelineRaw(src->fn1, cb, &cctx);
    if (ok && src->srcObj)
      ok = evalStreamPipelineRaw(src->srcObj, cb, &cctx);
    break;
  }
  default:
    break;
  }

  // Flush any buffered sorted stages in order.
  for (size_t idx = 1; idx < nStages; idx++) {
    if (stages[idx]->opKind != SOP_SORTED)
      continue;
    auto& buf = st[idx].buf;
    int32_t ek = stages[idx]->elemKind;
    void* cmp = stages[idx]->fn1;
    if (ek == SE_INT)
      std::stable_sort(buf.begin(), buf.end(), [](const JVal& a, const JVal& b) { return a.i() < b.i(); });
    else if (ek == SE_LONG)
      std::stable_sort(buf.begin(), buf.end(), [](const JVal& a, const JVal& b) { return a.l() < b.l(); });
    else if (ek == SE_DBL)
      std::stable_sort(buf.begin(), buf.end(), [](const JVal& a, const JVal& b) { return a.d() < b.d(); });
    else
      std::stable_sort(buf.begin(), buf.end(), [&](const JVal& a, const JVal& b) { return jvmCompareObjects(a.p(), b.p(), cmp) < 0; });
    ok = true;
    for (const JVal& v : buf) {
      if (!emit(emit, idx + 1, v)) {
        ok = false;
        break;
      }
    }
  }
  return ok;
}
template <typename SinkFn>
static bool evalStreamPipeline(JHeader* streamObj, SinkFn&& sink) {
  auto fn = std::forward<SinkFn>(sink);
  return evalStreamPipelineRaw(
      streamObj, [](void* p, JVal v) -> bool { return (*(decltype(&fn))p)(v); }, &fn);
}

// Collector kinds & recursive execution
enum CollectorKind : int32_t {
  CK_TO_LIST = 0,
  CK_TO_UNMOD_LIST,
  CK_TO_SET,
  CK_TO_MAP,
  CK_JOINING,
  CK_GROUPING_BY,
  CK_PARTITIONING_BY,
  CK_COUNTING,
  CK_SUMMING_INT,
  CK_SUMMING_LONG,
  CK_SUMMING_DBL,
  CK_AVERAGING_INT,
  CK_AVERAGING_LONG,
  CK_AVERAGING_DBL,
  CK_SUMMARIZING_INT,
  CK_SUMMARIZING_DBL,
  CK_MAPPING,
};

static JHeader* makeCollector(int32_t kind, JHeader* fn1 = nullptr, JHeader* fn2 = nullptr, JHeader* fn3 = nullptr,
                              JHeader* down = nullptr, JHeader* delim = nullptr, JHeader* pfx = nullptr, JHeader* sfx = nullptr) {
  JHeader* h = jvmNewObjRaw(gRt->clsCollector);
  JCollectorFields* f = (JCollectorFields*)(h + 1);
  f->kind = kind;
  f->fn1 = fn1;
  f->fn2 = fn2;
  f->fn3 = fn3;
  f->downstream = down;
  f->delim = delim;
  f->prefix = pfx;
  f->suffix = sfx;
  return h;
}

static void* runCollectorOnElems(JCollectorFields* c, const std::vector<void*>& elems) {
  switch (c->kind) {
  case CK_TO_LIST:
  case CK_TO_UNMOD_LIST: {
    JHeader* al = jvmNewObjRaw(gRt->clsArrayList);
    jvmAlInit(al, (int32_t)elems.size());
    for (void* e : elems)
      jvmAlAdd(al, e);
    if (c->kind == CK_TO_UNMOD_LIST) {
      JHeader* ul = jvmNewObjRaw(gRt->clsUnmodList);
      memcpy(ul + 1, &al, sizeof(al));
      return ul;
    }
    return al;
  }
  case CK_TO_SET: {
    JHeader* hs = jvmNewObjRaw(gRt->clsHashSet);
    jvmHsInit(hs, std::max<int32_t>(16, (int32_t)elems.size() * 2));
    for (void* e : elems)
      jvmHsAdd(hs, e);
    return hs;
  }
  case CK_TO_MAP: {
    JHeader* hm = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(hm, std::max<int32_t>(16, (int32_t)elems.size() * 2));
    for (void* e : elems) {
      void* k = (void*)(uintptr_t)callFn1(c->fn1, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)e);
      void* v = (void*)(uintptr_t)callFn1(c->fn2, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)e);
      if (jvmHmContainsKey(hm, k)) {
        if (!c->fn3)
          jvmThrowNew("java/lang/IllegalStateException", "Duplicate key");
        void* oldV = jvmHmGet(hm, k);
        v = (void*)(uintptr_t)callFn2(c->fn3, "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;",
                                      (uint64_t)(uintptr_t)oldV, (uint64_t)(uintptr_t)v);
      }
      jvmHmPut(hm, k, v);
    }
    return hm;
  }
  case CK_JOINING: {
    std::string res = c->prefix ? jstrToStd(c->prefix) : "";
    std::string d = c->delim ? jstrToStd(c->delim) : "";
    for (size_t i = 0; i < elems.size(); i++) {
      if (i && !d.empty())
        res += d;
      res += objectToStdString(elems[i]);
    }
    if (c->suffix)
      res += jstrToStd(c->suffix);
    return jvmNewString(res.data(), res.size());
  }
  case CK_GROUPING_BY: {
    JHeader* hm = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(hm, 16);
    std::vector<void*> groupKeys;
    std::vector<std::vector<void*>> groupBuckets;
    for (void* e : elems) {
      void* k = (void*)(uintptr_t)callFn1(c->fn1, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)e);
      int32_t found = -1;
      for (size_t gi = 0; gi < groupKeys.size(); gi++)
        if (groupKeys[gi] == k || (groupKeys[gi] && k && jvmObjectEquals(groupKeys[gi], k))) {
          found = (int32_t)gi;
          break;
        }
      if (found < 0) {
        found = (int32_t)groupKeys.size();
        groupKeys.push_back(k);
        groupBuckets.emplace_back();
      }
      groupBuckets[(size_t)found].push_back(e);
    }
    JCollectorFields* down = c->downstream ? (JCollectorFields*)(c->downstream + 1) : nullptr;
    JCollectorFields defList{};
    defList.kind = CK_TO_LIST;
    for (size_t gi = 0; gi < groupKeys.size(); gi++)
      jvmHmPut(hm, groupKeys[gi], runCollectorOnElems(down ? down : &defList, groupBuckets[gi]));
    return hm;
  }
  case CK_PARTITIONING_BY: {
    std::vector<void*> tElems, fElems;
    for (void* e : elems)
      if (callFn1(c->fn1, "test", "(Ljava/lang/Object;)Z", (uint64_t)(uintptr_t)e))
        tElems.push_back(e);
      else
        fElems.push_back(e);
    JCollectorFields* down = c->downstream ? (JCollectorFields*)(c->downstream + 1) : nullptr;
    JCollectorFields defList{};
    defList.kind = CK_TO_LIST;
    JHeader* hm = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(hm, 4);
    jvmHmPut(hm, jvmBoxBool(1), runCollectorOnElems(down ? down : &defList, tElems));
    jvmHmPut(hm, jvmBoxBool(0), runCollectorOnElems(down ? down : &defList, fElems));
    return hm;
  }
  case CK_COUNTING:
    return jvmBoxLong((int64_t)elems.size());
  case CK_SUMMING_INT: {
    int32_t s = 0;
    for (void* e : elems)
      s += (int32_t)callFn1(c->fn1, "applyAsInt", "(Ljava/lang/Object;)I", (uint64_t)(uintptr_t)e);
    return jvmBoxInt(s);
  }
  case CK_SUMMING_LONG: {
    int64_t s = 0;
    for (void* e : elems)
      s += (int64_t)callFn1(c->fn1, "applyAsLong", "(Ljava/lang/Object;)J", (uint64_t)(uintptr_t)e);
    return jvmBoxLong(s);
  }
  case CK_SUMMING_DBL: {
    double s = 0.0;
    for (void* e : elems)
      s += vmBitsToF64(callFn1(c->fn1, "applyAsDouble", "(Ljava/lang/Object;)D", (uint64_t)(uintptr_t)e));
    return jvmBoxDouble(s);
  }
  case CK_AVERAGING_INT: {
    double s = 0.0;
    for (void* e : elems)
      s += (double)(int32_t)callFn1(c->fn1, "applyAsInt", "(Ljava/lang/Object;)I", (uint64_t)(uintptr_t)e);
    return jvmBoxDouble(elems.empty() ? 0.0 : s / (double)elems.size());
  }
  case CK_AVERAGING_LONG: {
    double s = 0.0;
    for (void* e : elems)
      s += (double)(int64_t)callFn1(c->fn1, "applyAsLong", "(Ljava/lang/Object;)J", (uint64_t)(uintptr_t)e);
    return jvmBoxDouble(elems.empty() ? 0.0 : s / (double)elems.size());
  }
  case CK_AVERAGING_DBL: {
    double s = 0.0;
    for (void* e : elems)
      s += vmBitsToF64(callFn1(c->fn1, "applyAsDouble", "(Ljava/lang/Object;)D", (uint64_t)(uintptr_t)e));
    return jvmBoxDouble(elems.empty() ? 0.0 : s / (double)elems.size());
  }
  case CK_SUMMARIZING_INT: {
    JHeader* st = jvmNewObjRaw(gRt->clsIntSummaryStats);
    JIntSummaryFields* sf = (JIntSummaryFields*)(st + 1);
    sf->min = INT32_MAX;
    sf->max = INT32_MIN;
    for (void* e : elems) {
      int32_t v = (int32_t)callFn1(c->fn1, "applyAsInt", "(Ljava/lang/Object;)I", (uint64_t)(uintptr_t)e);
      sf->count++;
      sf->sum += v;
      sf->min = std::min(sf->min, v);
      sf->max = std::max(sf->max, v);
    }
    return st;
  }
  case CK_SUMMARIZING_DBL: {
    JHeader* st = jvmNewObjRaw(gRt->clsDoubleSummaryStats);
    JDoubleSummaryFields* sf = (JDoubleSummaryFields*)(st + 1);
    sf->min = INFINITY;
    sf->max = -INFINITY;
    for (void* e : elems) {
      double v = vmBitsToF64(callFn1(c->fn1, "applyAsDouble", "(Ljava/lang/Object;)D", (uint64_t)(uintptr_t)e));
      sf->count++;
      sf->sum += v;
      sf->min = jvmMathMinD(sf->min, v);
      sf->max = jvmMathMaxD(sf->max, v);
    }
    return st;
  }
  case CK_MAPPING: {
    std::vector<void*> mapped;
    mapped.reserve(elems.size());
    for (void* e : elems)
      mapped.push_back((void*)(uintptr_t)callFn1(c->fn1, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)e));
    return runCollectorOnElems((JCollectorFields*)(c->downstream + 1), mapped);
  }
  default:
    return nullptr;
  }
}

static JHeader* jvmCollectionToRefArray(void* coll) {
  std::vector<void*> tmp;
  void* itr = jvmListIterator(coll);
  while (jvmItrHasNext(itr))
    tmp.push_back(jvmItrNext(itr));
  JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), (int32_t)tmp.size());
  JHeader** el = (JHeader**)(arr + 1);
  for (size_t i = 0; i < tmp.size(); i++)
    el[i] = (JHeader*)tmp[i];
  return arr;
}

static void* jvmMapEntrySet(void* m) {
  JHeader* keys = (JHeader*)jvmMapKeySet(m);
  int32_t n = jvmListSize(keys);
  JHeader* res = jvmNewObjRaw(gRt->clsArrayList);
  jvmAlInit(res, n);
  for (int32_t i = 0; i < n; i++) {
    void* k = jvmListGet(keys, i);
    jvmAlAdd(res, makeMapEntry(k, jvmMapGet(m, k)));
  }
  return res;
}
static void* jvmMapPutIfAbsent(void* m, void* k, void* v) {
  if (!jvmMapContainsKey(m, k) || jvmMapGet(m, k) == nullptr)
    return jvmMapPut(m, k, v);
  return jvmMapGet(m, k);
}
static void* jvmMapComputeIfAbsent(void* m, void* k, void* fn) {
  void* cur = jvmMapGet(m, k);
  if (cur)
    return cur;
  void* nv = (void*)(uintptr_t)callFn1(fn, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)k);
  if (nv)
    jvmMapPut(m, k, nv);
  return nv;
}
static void* jvmMapMerge(void* m, void* k, void* val, void* fn) {
  if (!val || !fn)
    jvmThrowNew("java/lang/NullPointerException", "");
  void* old = jvmMapGet(m, k);
  void* nv = !old ? val
                  : (void*)(uintptr_t)callFn2(fn, "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;",
                                              (uint64_t)(uintptr_t)old, (uint64_t)(uintptr_t)val);
  if (!nv)
    jvmMapRemove(m, k);
  else
    jvmMapPut(m, k, nv);
  return nv;
}
static void jvmMapForEach(void* m, void* fn) {
  if (!fn)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* keys = (JHeader*)jvmMapKeySet(m);
  int32_t n = jvmListSize(keys);
  for (int32_t i = 0; i < n; i++) {
    void* k = jvmListGet(keys, i);
    callFn2(fn, "accept", "(Ljava/lang/Object;Ljava/lang/Object;)V", (uint64_t)(uintptr_t)k, (uint64_t)(uintptr_t)jvmMapGet(m, k));
  }
}
static void jvmListForEach(void* c, void* fn) {
  if (!fn)
    jvmThrowNew("java/lang/NullPointerException", "");
  void* itr = jvmListIterator(c);
  while (jvmItrHasNext(itr))
    callFn1(fn, "accept", "(Ljava/lang/Object;)V", (uint64_t)(uintptr_t)jvmItrNext(itr));
}
static int32_t jvmCollRemoveIf(void* c, void* pred) {
  if (!pred)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* cls = ((JHeader*)c)->cls;
  if (cls == gRt->clsUnmodList || cls == gRt->clsUnmodSet)
    jvmThrowNew("java/lang/UnsupportedOperationException", "");
  std::vector<void*> toKeep;
  bool removed = false;
  void* itr = jvmListIterator(c);
  while (jvmItrHasNext(itr)) {
    void* e = jvmItrNext(itr);
    if (callFn1(pred, "test", "(Ljava/lang/Object;)Z", (uint64_t)(uintptr_t)e))
      removed = true;
    else
      toKeep.push_back(e);
  }
  if (removed) {
    jvmListClear(c);
    for (void* e : toKeep)
      jvmListAdd(c, e);
  }
  return removed ? 1 : 0;
}
static void jvmListReplaceAll(void* c, void* op) {
  if (!op)
    jvmThrowNew("java/lang/NullPointerException", "");
  int32_t n = jvmListSize(c);
  for (int32_t i = 0; i < n; i++) {
    void* nv = (void*)(uintptr_t)callFn1(op, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)jvmListGet(c, i));
    jvmListSet(c, i, nv);
  }
}

// --- java/util/concurrent (Atomics, Locks, Synchronizers, ConcurrentHashMap, BlockingQueues, Executors, CompletableFuture) ---

static int64_t timeUnitToNanos(void* unitObj, int64_t duration) {
  if (!unitObj)
    return duration * 1000000LL;
  int32_t ord = jvmEnumOrdinal(unitObj);
  static constexpr int64_t kMul[7] = {1LL, 1000LL, 1000000LL, 1000000000LL, 60000000000LL, 3600000000000LL, 86400000000000LL};
  return ord >= 0 && ord < 7 ? duration * kMul[ord] : duration * 1000000LL;
}

static struct timespec makeAbsDeadlineNanos(int64_t deltaNanos) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  int64_t sec = deltaNanos / 1000000000LL;
  int64_t nsec = deltaNanos % 1000000000LL;
  ts.tv_sec += sec;
  ts.tv_nsec += nsec;
  if (ts.tv_nsec >= 1000000000L) {
    ts.tv_sec++;
    ts.tv_nsec -= 1000000000L;
  } else if (ts.tv_nsec < 0) {
    ts.tv_sec--;
    ts.tv_nsec += 1000000000L;
  }
  return ts;
}

// ReentrantLock & Condition
struct JReentrantLockState {
  pthread_mutex_t mtx;
  pthread_cond_t cv;
  pthread_t owner{};
  int32_t holdCount = 0;
  JReentrantLockState() {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&cv, nullptr);
  }
  ~JReentrantLockState() {
    pthread_cond_destroy(&cv);
    pthread_mutex_destroy(&mtx);
  }
};
struct JCondState {
  pthread_cond_t cv;
  JCondState() { pthread_cond_init(&cv, nullptr); }
  ~JCondState() { pthread_cond_destroy(&cv); }
};
struct JLatchState {
  pthread_mutex_t mtx;
  pthread_cond_t cv;
  int64_t count = 0;
  JLatchState(int64_t c) : count(c) {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&cv, nullptr);
  }
  ~JLatchState() {
    pthread_cond_destroy(&cv);
    pthread_mutex_destroy(&mtx);
  }
};
struct JSemState {
  pthread_mutex_t mtx;
  pthread_cond_t cv;
  int32_t permits = 0;
  JSemState(int32_t p) : permits(p) {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&cv, nullptr);
  }
  ~JSemState() {
    pthread_cond_destroy(&cv);
    pthread_mutex_destroy(&mtx);
  }
};
struct JConcMapLock {
  pthread_mutex_t mtx;
  JConcMapLock() {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&mtx, &attr);
    pthread_mutexattr_destroy(&attr);
  }
  ~JConcMapLock() { pthread_mutex_destroy(&mtx); }
};
struct JBlockQueueState {
  pthread_mutex_t mtx;
  pthread_cond_t notEmpty;
  pthread_cond_t notFull;
  JBlockQueueState() {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&notEmpty, nullptr);
    pthread_cond_init(&notFull, nullptr);
  }
  ~JBlockQueueState() {
    pthread_cond_destroy(&notFull);
    pthread_cond_destroy(&notEmpty);
    pthread_mutex_destroy(&mtx);
  }
};
struct JBlockQueueFields {
  JHeader* data;
  int64_t state;
  int32_t head;
  int32_t size;
  int32_t cap;
};
struct JConcMapFields {
  JHeader* inner;
  int64_t mtx;
};
struct JFutureState {
  pthread_mutex_t mtx;
  pthread_cond_t cv;
  bool done = false;
  bool hasExc = false;
  bool cancelled = false;
  JFutureState() {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&cv, nullptr);
  }
  ~JFutureState() {
    pthread_cond_destroy(&cv);
    pthread_mutex_destroy(&mtx);
  }
};
struct JFutureFields {
  JHeader* result;
  JHeader* exception;
  int64_t state;
};
static_assert(offsetof(JBlockQueueFields, cap) == 24 && offsetof(JFutureFields, state) == 16, "ConcurrentFields");

template <typename T>
static void deleteNative(void* p) {
  delete (T*)p;
}

static JReentrantLockState* getLockState(void* lockObj) {
  if (!lockObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  int64_t* sp = (int64_t*)((JHeader*)lockObj + 1);
  if (!*sp) {
    auto* st = new JReentrantLockState();
    *sp = (int64_t)(uintptr_t)st;
    jvmRegisterNative((JHeader*)lockObj, st, &deleteNative<JReentrantLockState>);
  }
  return (JReentrantLockState*)(uintptr_t)*sp;
}

// ConcurrentHashMap (thread-safe via recursive pthread_mutex_t)
static JConcMapFields* chmBody(void* m, JConcMapLock*& lk) {
  if (!m)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapFields* b = (JConcMapFields*)((JHeader*)m + 1);
  if (!b->mtx) {
    auto* l = new JConcMapLock();
    b->mtx = (int64_t)(uintptr_t)l;
    jvmRegisterNative((JHeader*)m, l, &deleteNative<JConcMapLock>);
  }
  lk = (JConcMapLock*)(uintptr_t)b->mtx;
  pthread_mutex_lock(&lk->mtx);
  if (!b->inner) {
    b->inner = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(b->inner, 16);
  }
  return b;
}
struct ChmGuard {
  JConcMapLock* lk;
  ~ChmGuard() {
    if (lk)
      pthread_mutex_unlock(&lk->mtx);
  }
};
static void jvmChmInit(void* m, int32_t cap) {
  JConcMapFields* b = (JConcMapFields*)((JHeader*)m + 1);
  auto* l = new JConcMapLock();
  b->mtx = (int64_t)(uintptr_t)l;
  jvmRegisterNative((JHeader*)m, l, &deleteNative<JConcMapLock>);
  b->inner = jvmNewObjRaw(gRt->clsHashMap);
  jvmHmInit(b->inner, cap > 0 ? cap : 16);
}
static void* jvmChmPut(void* m, void* k, void* v) {
  if (!k || !v)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmPut(b->inner, k, v);
}
static void* jvmChmGet(void* m, void* k) {
  if (!k)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmGet(b->inner, k);
}
static void* jvmChmGetOrDefault(void* m, void* k, void* def) {
  if (!k)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmGetOrDefault(b->inner, k, def);
}
static int32_t jvmChmContainsKey(void* m, void* k) {
  if (!k)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmContainsKey(b->inner, k);
}
static void* jvmChmRemove(void* m, void* k) {
  if (!k)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmRemove(b->inner, k);
}
static int32_t jvmChmSize(void* m) {
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmSize(b->inner);
}
static void jvmChmClear(void* m) {
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  jvmHmClear(b->inner);
}
static void* jvmChmKeySet(void* m) {
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmKeySet(b->inner);
}
static void* jvmChmValues(void* m) {
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  return jvmHmValues(b->inner);
}
static void* jvmChmPutIfAbsent(void* m, void* k, void* v) {
  if (!k || !v)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  if (jvmHmContainsKey(b->inner, k))
    return jvmHmGet(b->inner, k);
  return jvmHmPut(b->inner, k, v);
}
static void* jvmChmComputeIfAbsent(void* m, void* k, void* fn) {
  if (!k || !fn)
    jvmThrowNew("java/lang/NullPointerException", "");
  JConcMapLock* lk = nullptr;
  JConcMapFields* b = chmBody(m, lk);
  ChmGuard g{lk};
  if (void* cur = jvmHmGet(b->inner, k))
    return cur;
  void* nv = (void*)(uintptr_t)callFn1(fn, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)k);
  if (nv)
    jvmHmPut(b->inner, k, nv);
  return nv;
}
static void jvmChmForEach(void* m, void* fn) {
  if (!fn)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* keys = (JHeader*)jvmChmKeySet(m);
  int32_t n = jvmListSize(keys);
  for (int32_t i = 0; i < n; i++) {
    void* k = jvmListGet(keys, i);
    void* v = jvmChmGet(m, k);
    if (v)
      callFn2(fn, "accept", "(Ljava/lang/Object;Ljava/lang/Object;)V", (uint64_t)(uintptr_t)k, (uint64_t)(uintptr_t)v);
  }
}

// BlockingQueue (ArrayBlockingQueue & LinkedBlockingQueue)
static JBlockQueueState* bqState(void* q, JBlockQueueFields*& bf) {
  if (!q)
    jvmThrowNew("java/lang/NullPointerException", "");
  bf = (JBlockQueueFields*)((JHeader*)q + 1);
  if (!bf->state) {
    auto* st = new JBlockQueueState();
    bf->state = (int64_t)(uintptr_t)st;
    jvmRegisterNative((JHeader*)q, st, &deleteNative<JBlockQueueState>);
  }
  return (JBlockQueueState*)(uintptr_t)bf->state;
}
static void jvmBqInit(void* q, int32_t cap) {
  if (cap <= 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "capacity <= 0");
  JBlockQueueFields* bf = (JBlockQueueFields*)((JHeader*)q + 1);
  auto* st = new JBlockQueueState();
  bf->state = (int64_t)(uintptr_t)st;
  jvmRegisterNative((JHeader*)q, st, &deleteNative<JBlockQueueState>);
  int32_t initArr = std::min(cap, 16);
  bf->data = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), initArr);
  bf->head = 0;
  bf->size = 0;
  bf->cap = cap;
}
static void bqEnqueueLocked(JBlockQueueFields* bf, void* e) {
  int32_t arrLen = bf->data ? bf->data->len : 0;
  if (bf->size >= arrLen) {
    int32_t newLen = std::min(bf->cap, std::max(16, arrLen * 2));
    JHeader* na = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), newLen);
    void** dst = (void**)(na + 1);
    void** src = bf->data ? (void**)(bf->data + 1) : nullptr;
    for (int32_t i = 0; i < bf->size; i++)
      dst[i] = src[(bf->head + i) % arrLen];
    bf->data = na;
    bf->head = 0;
    arrLen = newLen;
  }
  ((void**)(bf->data + 1))[(bf->head + bf->size) % arrLen] = e;
  bf->size++;
}
static void* bqDequeueLocked(JBlockQueueFields* bf) {
  int32_t arrLen = bf->data->len;
  void** el = (void**)(bf->data + 1);
  void* res = el[bf->head];
  el[bf->head] = nullptr;
  bf->head = (bf->head + 1) % arrLen;
  bf->size--;
  return res;
}
static void jvmBqPut(void* q, void* e) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  while (bf->size >= bf->cap)
    pthread_cond_wait(&st->notFull, &st->mtx);
  bqEnqueueLocked(bf, e);
  pthread_cond_signal(&st->notEmpty);
  pthread_mutex_unlock(&st->mtx);
}
static void* jvmBqTake(void* q) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  while (bf->size == 0)
    pthread_cond_wait(&st->notEmpty, &st->mtx);
  void* res = bqDequeueLocked(bf);
  pthread_cond_signal(&st->notFull);
  pthread_mutex_unlock(&st->mtx);
  return res;
}
static int32_t jvmBqOffer(void* q, void* e) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  if (bf->size >= bf->cap) {
    pthread_mutex_unlock(&st->mtx);
    return 0;
  }
  bqEnqueueLocked(bf, e);
  pthread_cond_signal(&st->notEmpty);
  pthread_mutex_unlock(&st->mtx);
  return 1;
}
static int32_t jvmBqOfferTimed(void* q, void* e, int64_t timeout, void* unit) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  struct timespec ts = makeAbsDeadlineNanos(timeUnitToNanos(unit, timeout));
  pthread_mutex_lock(&st->mtx);
  while (bf->size >= bf->cap) {
    if (pthread_cond_timedwait(&st->notFull, &st->mtx, &ts) == ETIMEDOUT) {
      pthread_mutex_unlock(&st->mtx);
      return 0;
    }
  }
  bqEnqueueLocked(bf, e);
  pthread_cond_signal(&st->notEmpty);
  pthread_mutex_unlock(&st->mtx);
  return 1;
}
static void* jvmBqPoll(void* q) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  if (bf->size == 0) {
    pthread_mutex_unlock(&st->mtx);
    return nullptr;
  }
  void* res = bqDequeueLocked(bf);
  pthread_cond_signal(&st->notFull);
  pthread_mutex_unlock(&st->mtx);
  return res;
}
static void* jvmBqPollTimed(void* q, int64_t timeout, void* unit) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  struct timespec ts = makeAbsDeadlineNanos(timeUnitToNanos(unit, timeout));
  pthread_mutex_lock(&st->mtx);
  while (bf->size == 0) {
    if (pthread_cond_timedwait(&st->notEmpty, &st->mtx, &ts) == ETIMEDOUT) {
      pthread_mutex_unlock(&st->mtx);
      return nullptr;
    }
  }
  void* res = bqDequeueLocked(bf);
  pthread_cond_signal(&st->notFull);
  pthread_mutex_unlock(&st->mtx);
  return res;
}
static int32_t jvmBqSize(void* q) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  int32_t sz = bf->size;
  pthread_mutex_unlock(&st->mtx);
  return sz;
}
static int32_t jvmBqContains(void* q, void* e) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  int32_t arrLen = bf->data ? bf->data->len : 0;
  void** el = bf->data ? (void**)(bf->data + 1) : nullptr;
  int32_t found = 0;
  for (int32_t i = 0; i < bf->size; i++) {
    void* cur = el[(bf->head + i) % arrLen];
    if (cur == e || (cur && e && jvmObjectEquals(cur, e))) {
      found = 1;
      break;
    }
  }
  pthread_mutex_unlock(&st->mtx);
  return found;
}
static void jvmBqClear(void* q) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  bf->head = 0;
  bf->size = 0;
  pthread_cond_broadcast(&st->notFull);
  pthread_mutex_unlock(&st->mtx);
}
static void* jvmBqIterator(void* q) {
  JBlockQueueFields* bf = nullptr;
  JBlockQueueState* st = bqState(q, bf);
  pthread_mutex_lock(&st->mtx);
  JHeader* snap = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), bf->size);
  void** dst = (void**)(snap + 1);
  int32_t arrLen = bf->data ? bf->data->len : 0;
  void** src = bf->data ? (void**)(bf->data + 1) : nullptr;
  for (int32_t i = 0; i < bf->size; i++)
    dst[i] = src[(bf->head + i) % arrLen];
  int32_t sz = bf->size;
  pthread_mutex_unlock(&st->mtx);
  return jvmMakeItr(snap, sz);
}

// ExecutorService, Future & CompletableFuture
static JHeader* jvmMakeFuture(bool done = false, void* res = nullptr) {
  JHeader* f = jvmNewObjRaw(gRt->clsCompletableFuture);
  JFutureFields* ff = (JFutureFields*)(f + 1);
  auto* st = new JFutureState();
  st->done = done;
  ff->result = (JHeader*)res;
  ff->exception = nullptr;
  ff->state = (int64_t)(uintptr_t)st;
  jvmRegisterNative(f, st, &deleteNative<JFutureState>);
  return f;
}
static JFutureState* futureState(void* fObj) {
  if (!fObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JFutureFields* ff = (JFutureFields*)((JHeader*)fObj + 1);
  if (!ff->state) {
    auto* st = new JFutureState();
    ff->state = (int64_t)(uintptr_t)st;
    jvmRegisterNative((JHeader*)fObj, st, &deleteNative<JFutureState>);
  }
  return (JFutureState*)(uintptr_t)ff->state;
}
static bool jvmFutureComplete(void* fObj, void* res, void* exc) {
  JFutureState* st = futureState(fObj);
  JFutureFields* ff = (JFutureFields*)((JHeader*)fObj + 1);
  pthread_mutex_lock(&st->mtx);
  if (st->done) {
    pthread_mutex_unlock(&st->mtx);
    return false;
  }
  ff->result = (JHeader*)res;
  ff->exception = (JHeader*)exc;
  st->hasExc = (exc != nullptr);
  st->done = true;
  pthread_cond_broadcast(&st->cv);
  pthread_mutex_unlock(&st->mtx);
  return true;
}
static void* jvmFutureGet(void* fObj, bool uncheckedJoin) {
  JFutureState* st = futureState(fObj);
  JFutureFields* ff = (JFutureFields*)((JHeader*)fObj + 1);
  pthread_mutex_lock(&st->mtx);
  while (!st->done)
    pthread_cond_wait(&st->cv, &st->mtx);
  bool hasExc = st->hasExc;
  void* res = ff->result;
  void* exc = ff->exception;
  pthread_mutex_unlock(&st->mtx);
  if (hasExc && exc) {
    JHeader* wrap = jvmMakeException(uncheckedJoin ? "java/util/concurrent/CompletionException"
                                                   : "java/util/concurrent/ExecutionException",
                                     objectToStdString(exc));
    memcpy((uint8_t*)wrap + gRt->clsThrowable->fields[2].offset, &exc, sizeof(exc));
    jvmThrowObj(wrap);
  }
  return res;
}

struct JExecTask {
  std::function<void()> fn;
};
struct JExecutorState {
  pthread_mutex_t mtx;
  pthread_cond_t cv;
  pthread_cond_t termCv;
  std::vector<pthread_t> workers;
  std::deque<JExecTask> queue;
  bool shutdown = false;
  bool joined = false;
  int32_t aliveWorkers = 0;
  JExecutorState() {
    pthread_mutex_init(&mtx, nullptr);
    pthread_cond_init(&cv, nullptr);
    pthread_cond_init(&termCv, nullptr);
  }
  ~JExecutorState() {
    pthread_cond_destroy(&termCv);
    pthread_cond_destroy(&cv);
    pthread_mutex_destroy(&mtx);
  }
};
static pthread_mutex_t gExecListMtx = PTHREAD_MUTEX_INITIALIZER;
static std::vector<JExecutorState*> gAllExecutors;
static JExecutorState* gCommonPool = nullptr;

static void* jvmExecutorWorker(void* arg) {
  volatile int stackAnchor = 0;
  gStackBottom = (uintptr_t)&stackAnchor;
  gInterpTop = nullptr;
  gExcTop = nullptr;
  gPendingExc = nullptr;
  gSyncStack.clear();

  JExecutorState* ex = (JExecutorState*)arg;
  while (true) {
    JExecTask task;
    pthread_mutex_lock(&ex->mtx);
    while (ex->queue.empty() && !ex->shutdown)
      pthread_cond_wait(&ex->cv, &ex->mtx);
    if (ex->queue.empty() && ex->shutdown) {
      ex->aliveWorkers--;
      if (ex->aliveWorkers == 0)
        pthread_cond_broadcast(&ex->termCv);
      pthread_mutex_unlock(&ex->mtx);
      break;
    }
    task = std::move(ex->queue.front());
    ex->queue.pop_front();
    pthread_mutex_unlock(&ex->mtx);
    task.fn();
  }
  gLiveThreads.fetch_sub(1, std::memory_order_release);
  return nullptr;
}

static JExecutorState* createExecutorState(int32_t nThreads) {
  if (nThreads <= 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "nThreads <= 0");
  jvmEnterMultiThreaded();
  auto* ex = new JExecutorState();
  ex->aliveWorkers = nThreads;
  ex->workers.resize((size_t)nThreads);
  pthread_mutex_lock(&gExecListMtx);
  gAllExecutors.push_back(ex);
  pthread_mutex_unlock(&gExecListMtx);
  for (int32_t i = 0; i < nThreads; i++) {
    gLiveThreads.fetch_add(1, std::memory_order_acq_rel);
    if (pthread_create(&ex->workers[(size_t)i], nullptr, jvmExecutorWorker, ex) != 0) {
      gLiveThreads.fetch_sub(1, std::memory_order_release);
      pthread_mutex_lock(&ex->mtx);
      ex->aliveWorkers--;
      pthread_mutex_unlock(&ex->mtx);
    }
  }
  return ex;
}

static void executorEnqueue(JExecutorState* ex, std::function<void()> fn) {
  pthread_mutex_lock(&ex->mtx);
  if (ex->shutdown) {
    pthread_mutex_unlock(&ex->mtx);
    jvmThrowNew("java/lang/IllegalStateException", "ExecutorService is shut down");
  }
  ex->queue.push_back({std::move(fn)});
  pthread_cond_signal(&ex->cv);
  pthread_mutex_unlock(&ex->mtx);
}

static bool executorShutdownAndJoin(JExecutorState* ex, int64_t timeoutNanos, bool doWait) {
  pthread_mutex_lock(&ex->mtx);
  ex->shutdown = true;
  pthread_cond_broadcast(&ex->cv);
  if (!doWait) {
    pthread_mutex_unlock(&ex->mtx);
    return ex->aliveWorkers == 0;
  }
  if (timeoutNanos < 0) {
    while (ex->aliveWorkers > 0)
      pthread_cond_wait(&ex->termCv, &ex->mtx);
  } else {
    struct timespec ts = makeAbsDeadlineNanos(timeoutNanos);
    while (ex->aliveWorkers > 0)
      if (pthread_cond_timedwait(&ex->termCv, &ex->mtx, &ts) == ETIMEDOUT)
        break;
  }
  bool done = ex->aliveWorkers == 0;
  bool doJoin = done && !ex->joined;
  if (doJoin)
    ex->joined = true;
  pthread_mutex_unlock(&ex->mtx);
  if (doJoin)
    for (pthread_t t : ex->workers)
      pthread_join(t, nullptr);
  return done;
}

static JExecutorState* getCommonPool() {
  pthread_mutex_lock(&gExecListMtx);
  JExecutorState* p = gCommonPool;
  pthread_mutex_unlock(&gExecListMtx);
  if (p)
    return p;
  JExecutorState* created = createExecutorState(4);
  pthread_mutex_lock(&gExecListMtx);
  if (!gCommonPool)
    gCommonPool = created;
  p = gCommonPool;
  pthread_mutex_unlock(&gExecListMtx);
  if (p != created)
    executorShutdownAndJoin(created, -1, true);
  return p;
}

static void jvmShutdownAllExecutors() {
  std::vector<JExecutorState*> list;
  pthread_mutex_lock(&gExecListMtx);
  list.swap(gAllExecutors);
  gCommonPool = nullptr;
  pthread_mutex_unlock(&gExecListMtx);
  for (JExecutorState* ex : list) {
    executorShutdownAndJoin(ex, -1, true);
    delete ex;
  }
}

static void runTaskIntoFuture(JHeader* fut, std::function<void*()> body) {
  ExcFrame ef;
  ef.prev = nullptr;
  ef.savedInterp = nullptr;
  ef.savedSyncDepth = 0;
  gExcTop = &ef;
  if (setjmp(ef.jb) != 0) {
    gExcTop = nullptr;
    JHeader* exc = gPendingExc;
    gPendingExc = nullptr;
    jvmFutureComplete(fut, nullptr, exc);
    return;
  }
  void* res = body();
  gExcTop = nullptr;
  jvmFutureComplete(fut, res, nullptr);
}

// --- java/nio/file & java/nio/ByteBuffer & StandardCharsets ---

struct JByteBufFields {
  JHeader* hb;
  int32_t pos;
  int32_t lim;
  int32_t cap;
  int32_t mark;
  uint8_t bigEndian;
};
static_assert(offsetof(JByteBufFields, pos) == 8 && offsetof(JByteBufFields, bigEndian) == 24, "JByteBufFields");

static JByteBufFields* bbBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JByteBufFields*)((JHeader*)p + 1);
}
static void bbCheckRead(JByteBufFields* b, int32_t at, int32_t sz, bool indexed) {
  if (at < 0 || at + sz > b->lim)
    jvmThrowNew(indexed ? "java/lang/IndexOutOfBoundsException" : "java/nio/BufferUnderflowException", "");
}
static void bbCheckWrite(JByteBufFields* b, int32_t at, int32_t sz, bool indexed) {
  if (at < 0 || at + sz > b->lim)
    jvmThrowNew(indexed ? "java/lang/IndexOutOfBoundsException" : "java/nio/BufferOverflowException", "");
}
static uint64_t bbReadInt(const uint8_t* p, int sz, bool be) {
  uint64_t v = 0;
  if (be)
    for (int i = 0; i < sz; i++)
      v = (v << 8) | p[i];
  else
    for (int i = sz - 1; i >= 0; i--)
      v = (v << 8) | p[i];
  return v;
}
static void bbWriteInt(uint8_t* p, int sz, uint64_t v, bool be) {
  if (be) {
    for (int i = sz - 1; i >= 0; i--) {
      p[i] = (uint8_t)(v & 0xffu);
      v >>= 8;
    }
  } else {
    for (int i = 0; i < sz; i++) {
      p[i] = (uint8_t)(v & 0xffu);
      v >>= 8;
    }
  }
}

static JHeader* makePathObj(const std::string& p) {
  JHeader* h = jvmNewObjRaw(gRt->clsPath);
  JHeader* ps = jvmNewString(p.data(), p.size());
  memcpy(h + 1, &ps, sizeof(ps));
  return h;
}
static std::string pathObjStr(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* s = nullptr;
  memcpy(&s, (JHeader*)p + 1, sizeof(s));
  return s ? jstrToStd(s) : "";
}
static std::string normalizePathStr(const std::string& raw) {
  if (raw.empty())
    return "";
  bool abs = raw[0] == '/';
  std::vector<std::string> parts;
  size_t i = 0;
  while (i < raw.size()) {
    while (i < raw.size() && raw[i] == '/')
      i++;
    size_t st = i;
    while (i < raw.size() && raw[i] != '/')
      i++;
    if (i == st)
      break;
    std::string seg = raw.substr(st, i - st);
    if (seg == ".")
      continue;
    if (seg == "..") {
      if (!parts.empty() && parts.back() != "..")
        parts.pop_back();
      else if (!abs)
        parts.push_back("..");
    } else
      parts.push_back(std::move(seg));
  }
  std::string out = abs ? "/" : "";
  for (size_t k = 0; k < parts.size(); k++) {
    if (k)
      out.push_back('/');
    out += parts[k];
  }
  return out;
}
static std::string joinPathStr(const std::string& base, const std::string& other) {
  if (other.empty())
    return base;
  if (other[0] == '/' || base.empty())
    return other;
  if (base.back() == '/')
    return base + other;
  return base + "/" + other;
}
static void mkdirsRecursive(const std::string& p) {
  if (p.empty())
    return;
  struct stat st;
  if (stat(p.c_str(), &st) == 0) {
    if (S_ISDIR(st.st_mode))
      return;
    jvmThrowNew("java/nio/file/FileAlreadyExistsException", p);
  }
  size_t pos = (p[0] == '/') ? 1 : 0;
  while (pos <= p.size()) {
    size_t sl = p.find('/', pos);
    std::string sub = sl == std::string::npos ? p : p.substr(0, sl);
    if (!sub.empty() && mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST)
      jvmThrowNew("java/io/IOException", "Failed to create directory: " + sub);
    if (sl == std::string::npos)
      break;
    pos = sl + 1;
  }
}

// --- java/time (Howard Hinnant exact Gregorian calendar math + ISO-8601 + DateTimeFormatter) ---

struct JInstantFields {
  int64_t seconds;
  int32_t nanos;
};
struct JLocalDateFields {
  int32_t year, month, day;
};
struct JLocalTimeFields {
  int32_t hour, minute, second, nano;
};
struct JLocalDateTimeFields {
  int32_t year, month, day, hour, minute, second, nano;
};
struct JPeriodFields {
  int32_t years, months, days;
};
struct JDtfFields {
  JHeader* pattern;
  int32_t kind;
};
static_assert(offsetof(JInstantFields, nanos) == 8 && offsetof(JLocalDateTimeFields, nano) == 24, "TimeFields");

static bool isLeapYearGreg(int64_t y) { return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0); }
static int32_t daysInMonthGreg(int64_t y, int32_t m) {
  static constexpr int8_t kDim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  return m == 2 && isLeapYearGreg(y) ? 29 : (m >= 1 && m <= 12 ? kDim[m - 1] : 30);
}
// Howard Hinnant's exact civil <-> epoch-day (1970-01-01 = 0) algorithms
static int64_t daysFromCivil(int64_t y, int32_t m, int32_t d) {
  y -= (m <= 2) ? 1 : 0;
  int64_t era = (y >= 0 ? y : y - 399) / 400;
  uint32_t yoe = (uint32_t)(y - era * 400);
  uint32_t doy = (153u * (uint32_t)(m + (m > 2 ? -3 : 9)) + 2u) / 5u + (uint32_t)d - 1u;
  uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return era * 146097LL + (int64_t)doe - 719468LL;
}
static void civilFromDays(int64_t z, int32_t& yOut, int32_t& mOut, int32_t& dOut) {
  z += 719468LL;
  int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
  uint32_t doe = (uint32_t)(z - era * 146097LL);
  uint32_t yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
  int64_t y = (int64_t)yoe + era * 400LL;
  uint32_t doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
  uint32_t mp = (5u * doy + 2u) / 153u;
  dOut = (int32_t)(doy - (153u * mp + 2u) / 5u + 1u);
  mOut = (int32_t)(mp + (mp < 10u ? 3u : (uint32_t)-9));
  yOut = (int32_t)(y + (mOut <= 2 ? 1 : 0));
}
static int32_t dayOfWeekFromEpochDay(int64_t ed) {
  // 1970-01-01 was Thursday (4); returns 1=Mon .. 7=Sun
  int64_t r = (ed + 3) % 7;
  if (r < 0)
    r += 7;
  return (int32_t)r + 1;
}
static JHeader* getDayOfWeekObj(int32_t isoDow) {
  static constexpr const char* kNames[7] = {"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"};
  if (isoDow < 1 || isoDow > 7)
    jvmThrowNew("java/time/DateTimeException", "Invalid DayOfWeek");
  JField* f = gRt->findField(gRt->clsDayOfWeek, kNames[isoDow - 1]);
  return f ? (JHeader*)(uintptr_t)gRt->clsDayOfWeek->statics[f->offset] : nullptr;
}
static JHeader* makeInstant(int64_t sec, int64_t nanoAdj) {
  int64_t q = nanoAdj / 1000000000LL;
  int64_t r = nanoAdj % 1000000000LL;
  if (r < 0) {
    r += 1000000000LL;
    q--;
  }
  JHeader* h = jvmNewObjRaw(gRt->clsInstant);
  JInstantFields* f = (JInstantFields*)(h + 1);
  f->seconds = sec + q;
  f->nanos = (int32_t)r;
  return h;
}
static JHeader* makeDuration(int64_t sec, int64_t nanoAdj) {
  int64_t q = nanoAdj / 1000000000LL;
  int64_t r = nanoAdj % 1000000000LL;
  if (r < 0) {
    r += 1000000000LL;
    q--;
  }
  JHeader* h = jvmNewObjRaw(gRt->clsDuration);
  JInstantFields* f = (JInstantFields*)(h + 1);
  f->seconds = sec + q;
  f->nanos = (int32_t)r;
  return h;
}
static JHeader* makeLocalDate(int32_t y, int32_t m, int32_t d) {
  if (m < 1 || m > 12 || d < 1 || d > daysInMonthGreg(y, m))
    jvmThrowNew("java/time/DateTimeException", "Invalid LocalDate");
  JHeader* h = jvmNewObjRaw(gRt->clsLocalDate);
  JLocalDateFields* f = (JLocalDateFields*)(h + 1);
  f->year = y;
  f->month = m;
  f->day = d;
  return h;
}
static JHeader* makeLocalTime(int32_t hh, int32_t mm, int32_t ss, int32_t ns) {
  if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59 || ns < 0 || ns > 999999999)
    jvmThrowNew("java/time/DateTimeException", "Invalid LocalTime");
  JHeader* h = jvmNewObjRaw(gRt->clsLocalTime);
  JLocalTimeFields* f = (JLocalTimeFields*)(h + 1);
  f->hour = hh;
  f->minute = mm;
  f->second = ss;
  f->nano = ns;
  return h;
}
static JHeader* makeLocalDateTime(int32_t y, int32_t mo, int32_t d, int32_t hh, int32_t mm, int32_t ss, int32_t ns) {
  if (mo < 1 || mo > 12 || d < 1 || d > daysInMonthGreg(y, mo) || hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 59 || ns < 0 || ns > 999999999)
    jvmThrowNew("java/time/DateTimeException", "Invalid LocalDateTime");
  JHeader* h = jvmNewObjRaw(gRt->clsLocalDateTime);
  JLocalDateTimeFields* f = (JLocalDateTimeFields*)(h + 1);
  f->year = y;
  f->month = mo;
  f->day = d;
  f->hour = hh;
  f->minute = mm;
  f->second = ss;
  f->nano = ns;
  return h;
}
static JHeader* makePeriod(int32_t y, int32_t m, int32_t d) {
  JHeader* h = jvmNewObjRaw(gRt->clsPeriod);
  JPeriodFields* f = (JPeriodFields*)(h + 1);
  f->years = y;
  f->months = m;
  f->days = d;
  return h;
}
static std::string fmtIsoDate(int32_t y, int32_t m, int32_t d) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);
  return buf;
}
static std::string fmtIsoTime(int32_t hh, int32_t mm, int32_t ss, int32_t ns, bool forceSec = false) {
  char buf[48];
  if (ns > 0) {
    int n = snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%09d", hh, mm, ss, ns);
    while (n > 0 && buf[n - 1] == '0')
      n--;
    return std::string(buf, (size_t)n);
  }
  if (ss > 0 || forceSec)
    snprintf(buf, sizeof(buf), "%02d:%02d:%02d", hh, mm, ss);
  else
    snprintf(buf, sizeof(buf), "%02d:%02d", hh, mm);
  return buf;
}
static std::string instantToStdString(void* obj) {
  JInstantFields* f = (JInstantFields*)((JHeader*)obj + 1);
  int64_t ed = f->seconds >= 0 ? (f->seconds / 86400LL) : ((f->seconds - 86399LL) / 86400LL);
  int64_t sod = f->seconds - ed * 86400LL;
  int32_t y, m, d;
  civilFromDays(ed, y, m, d);
  return fmtIsoDate(y, m, d) + "T" + fmtIsoTime((int32_t)(sod / 3600), (int32_t)((sod % 3600) / 60), (int32_t)(sod % 60), f->nanos, true) + "Z";
}
static std::string durationToStdString(void* obj) {
  JInstantFields* f = (JInstantFields*)((JHeader*)obj + 1);
  if (f->seconds == 0 && f->nanos == 0)
    return "PT0S";
  int64_t effSec = f->seconds;
  int32_t effNano = f->nanos;
  if (effSec < 0 && effNano > 0) {
    effSec++;
    effNano = 1000000000 - effNano;
  }
  int64_t hrs = effSec / 3600;
  int32_t mins = (int32_t)((effSec % 3600) / 60);
  int32_t secs = (int32_t)(effSec % 60);
  std::string out = "PT";
  if (hrs != 0)
    out += std::to_string((long long)hrs) + "H";
  if (mins != 0)
    out += std::to_string(mins) + "M";
  if (secs != 0 || effNano != 0 || out.size() == 2) {
    if (f->seconds < 0 && effSec == 0 && effNano > 0)
      out += "-0";
    else
      out += std::to_string(secs);
    if (effNano != 0) {
      char nb[16];
      int n = snprintf(nb, sizeof(nb), ".%09d", effNano);
      while (n > 0 && nb[n - 1] == '0')
        n--;
      out.append(nb, (size_t)n);
    }
    out.push_back('S');
  }
  return out;
}
static std::string periodToStdString(void* obj) {
  JPeriodFields* f = (JPeriodFields*)((JHeader*)obj + 1);
  if (f->years == 0 && f->months == 0 && f->days == 0)
    return "P0D";
  std::string s = "P";
  if (f->years)
    s += std::to_string(f->years) + "Y";
  if (f->months)
    s += std::to_string(f->months) + "M";
  if (f->days)
    s += std::to_string(f->days) + "D";
  return s;
}
static bool parseIsoDateStr(const std::string& s, int32_t& y, int32_t& m, int32_t& d) {
  return sscanf(s.c_str(), "%d-%d-%d", &y, &m, &d) == 3;
}
static bool parseIsoTimeStr(const std::string& s, int32_t& hh, int32_t& mm, int32_t& ss, int32_t& ns) {
  ss = ns = 0;
  int n = sscanf(s.c_str(), "%d:%d:%d", &hh, &mm, &ss);
  if (n < 2)
    return false;
  size_t dot = s.find('.');
  if (dot != std::string::npos) {
    std::string frac = s.substr(dot + 1);
    while (frac.size() < 9)
      frac.push_back('0');
    ns = (int32_t)strtol(frac.substr(0, 9).c_str(), nullptr, 10);
  }
  return true;
}
static std::string dtfFormat(void* fmtObj, void* temporalObj) {
  if (!fmtObj || !temporalObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JDtfFields* df = (JDtfFields*)((JHeader*)fmtObj + 1);
  JHeader* th = (JHeader*)temporalObj;
  int32_t y = 0, mo = 0, d = 0, hh = 0, mi = 0, ss = 0, ns = 0;
  if (th->cls == gRt->clsLocalDate) {
    auto* f = (JLocalDateFields*)(th + 1);
    y = f->year;
    mo = f->month;
    d = f->day;
  } else if (th->cls == gRt->clsLocalTime) {
    auto* f = (JLocalTimeFields*)(th + 1);
    hh = f->hour;
    mi = f->minute;
    ss = f->second;
    ns = f->nano;
  } else if (th->cls == gRt->clsLocalDateTime) {
    auto* f = (JLocalDateTimeFields*)(th + 1);
    y = f->year;
    mo = f->month;
    d = f->day;
    hh = f->hour;
    mi = f->minute;
    ss = f->second;
    ns = f->nano;
  }
  if (df->kind == 1)
    return fmtIsoDate(y, mo, d);
  if (df->kind == 2)
    return fmtIsoTime(hh, mi, ss, ns);
  if (df->kind == 3)
    return fmtIsoDate(y, mo, d) + "T" + fmtIsoTime(hh, mi, ss, ns);
  std::string pat = df->pattern ? jstrToStd(df->pattern) : "";
  std::string out;
  for (size_t i = 0; i < pat.size();) {
    if (pat[i] == '\'') {
      i++;
      while (i < pat.size() && pat[i] != '\'')
        out.push_back(pat[i++]);
      if (i < pat.size())
        i++;
      continue;
    }
    char c = pat[i];
    size_t j = i;
    while (j < pat.size() && pat[j] == c)
      j++;
    size_t cnt = j - i;
    char buf[32];
    if (c == 'y') {
      snprintf(buf, sizeof(buf), cnt == 2 ? "%02d" : "%04d", cnt == 2 ? (y % 100) : y);
      out += buf;
    } else if (c == 'M') {
      snprintf(buf, sizeof(buf), cnt >= 2 ? "%02d" : "%d", mo);
      out += buf;
    } else if (c == 'd') {
      snprintf(buf, sizeof(buf), cnt >= 2 ? "%02d" : "%d", d);
      out += buf;
    } else if (c == 'H') {
      snprintf(buf, sizeof(buf), cnt >= 2 ? "%02d" : "%d", hh);
      out += buf;
    } else if (c == 'm') {
      snprintf(buf, sizeof(buf), cnt >= 2 ? "%02d" : "%d", mi);
      out += buf;
    } else if (c == 's') {
      snprintf(buf, sizeof(buf), cnt >= 2 ? "%02d" : "%d", ss);
      out += buf;
    } else if (c == 'S') {
      snprintf(buf, sizeof(buf), "%09d", ns);
      out.append(buf, std::min<size_t>(cnt, 9));
    } else {
      out.append(pat, i, cnt);
    }
    i = j;
  }
  return out;
}
static bool dtfParseFields(void* fmtObj, const std::string& text,
                           int32_t& y, int32_t& mo, int32_t& d, int32_t& hh, int32_t& mi, int32_t& ss, int32_t& ns) {
  JDtfFields* df = (JDtfFields*)((JHeader*)fmtObj + 1);
  if (df->kind == 1)
    return parseIsoDateStr(text, y, mo, d);
  if (df->kind == 2)
    return parseIsoTimeStr(text, hh, mi, ss, ns);
  if (df->kind == 3) {
    size_t tp = text.find('T');
    return tp != std::string::npos && parseIsoDateStr(text.substr(0, tp), y, mo, d) &&
           parseIsoTimeStr(text.substr(tp + 1), hh, mi, ss, ns);
  }
  std::string pat = df->pattern ? jstrToStd(df->pattern) : "";
  size_t pi = 0, ti = 0;
  auto readDigits = [&](size_t maxN) -> int32_t {
    size_t st = ti;
    while (ti < text.size() && ti - st < maxN && text[ti] >= '0' && text[ti] <= '9')
      ti++;
    if (ti == st)
      return -1;
    return (int32_t)strtol(text.substr(st, ti - st).c_str(), nullptr, 10);
  };
  while (pi < pat.size()) {
    if (pat[pi] == '\'') {
      pi++;
      while (pi < pat.size() && pat[pi] != '\'') {
        if (ti >= text.size() || text[ti] != pat[pi])
          return false;
        pi++;
        ti++;
      }
      if (pi < pat.size())
        pi++;
      continue;
    }
    char c = pat[pi];
    size_t j = pi;
    while (j < pat.size() && pat[j] == c)
      j++;
    size_t cnt = j - pi;
    if (c == 'y' || c == 'M' || c == 'd' || c == 'H' || c == 'm' || c == 's' || c == 'S') {
      int32_t v = readDigits(c == 'y' ? (cnt == 2 ? 2 : 4) : (c == 'S' ? cnt : 2));
      if (v < 0)
        return false;
      if (c == 'y')
        y = cnt == 2 ? (2000 + v) : v;
      else if (c == 'M')
        mo = v;
      else if (c == 'd')
        d = v;
      else if (c == 'H')
        hh = v;
      else if (c == 'm')
        mi = v;
      else if (c == 's')
        ss = v;
      else if (c == 'S') {
        int64_t scaled = v;
        for (size_t k = cnt; k < 9; k++)
          scaled *= 10;
        ns = (int32_t)scaled;
      }
    } else {
      for (size_t k = 0; k < cnt; k++) {
        if (ti >= text.size() || text[ti] != c)
          return false;
        ti++;
      }
    }
    pi = j;
  }
  return ti == text.size();
}

// --- Unified Built-in JDK Host Table (shared by Interpreter & JIT) ---

static int32_t jvmListIsEmpty(void* c) { return jvmListSize(c) == 0 ? 1 : 0; }
static void jvmSbInitEmpty(void* sb) { jvmSbInitStr(sb, nullptr); }
static void jvmSbInitCap(void* sb, int32_t) { jvmSbInitStr(sb, nullptr); }
static int32_t jvmStrIsEmpty(void* s) { return jvmStrLen(s) == 0 ? 1 : 0; }
static void* jvmStrId(void* s) { return s; }

static JHeader* jvmStreamFromRefArray(JHeader* arr);
static void* jvmStrLines(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  const char* p = jstrData((JHeader*)s);
  size_t n = (size_t)((JHeader*)s)->len;
  std::vector<JHeader*> lines;
  size_t i = 0;
  while (i < n) {
    size_t st = i;
    while (i < n && p[i] != '\n' && p[i] != '\r')
      i++;
    lines.push_back(jvmNewString(p + st, i - st));
    if (i < n) {
      if (p[i] == '\r' && i + 1 < n && p[i + 1] == '\n')
        i += 2;
      else
        i++;
    }
  }
  JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/String;"), (int32_t)lines.size());
  JHeader** el = (JHeader**)(arr + 1);
  for (size_t k = 0; k < lines.size(); k++)
    el[k] = lines[k];
  return jvmStreamFromRefArray(arr);
}
static void* jvmNewStringBox() {
  JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + sizeof(JHeader*), HK_STRING_BOX);
  h->len = 0;
  h->cls = gRt->clsString;
  return h;
}
static void jvmStrBoxSet(void* boxObj, JHeader* inner) {
  JHeader* h = (JHeader*)boxObj;
  h->kind = (h->kind & ~0xffu) | HK_STRING_BOX;
  h->len = inner ? inner->len : 0;
  memcpy(h + 1, &inner, sizeof(inner));
}

struct BuiltinDesc {
  const char* cls;
  const char* method;
  const char* pMatch;  // nullptr=any, "@desc"=exact md, else normalized pRaw ('I' matches B/S/I, 'L' matches L/[)
  const char* host;
  void* fn;
  const char* sig;  // "<ret><params...>" with V,I,J,F,D,L
  int32_t defArg = 0;
  bool hasDefArg = false;
};

static u8 sigCharToIR(char c) {
  return c == 'V' ? IT_VOID : c == 'F' ? IT_F32
                          : c == 'D'   ? IT_F64
                                       : IT_W;
}

static uint32_t sigToCode(const char* sig) {
  auto rk = [](char c) -> uint32_t {
    return c == 'V' ? 0u : c == 'F' ? 2u
                       : c == 'D'   ? 3u
                                    : 1u;
  };
  auto ak = [](char c) -> uint32_t {
    return c == 'F' ? 1u : c == 'D' ? 2u
                                    : 0u;
  };
  uint32_t code = rk(sig[0]);
  for (uint32_t i = 0; sig[i + 1]; i++)
    code |= ak(sig[i + 1]) << (2u + 2u * i);
  return code;
}

static const BuiltinDesc kBuiltinDescs[] = {
    // java/lang/Object
    {"java/lang/Object", "equals", nullptr, "jvm_obj_equals", (void*)&jvmObjectEquals, "ILL"},
    {"java/lang/Object", "hashCode", nullptr, "jvm_obj_hashcode", (void*)&jvmObjectHashCode, "IL"},
    {"java/lang/Object", "toString", nullptr, "jvm_obj_tostring", (void*)&jvmObjectToString, "LL"},
    {"java/lang/Object", "getClass", nullptr, "jvm_obj_getclass", (void*)&jvmObjectGetClass, "LL"},
    // java/lang/Class
    {"java/lang/Class", "forName", nullptr, "jvm_cls_forname", (void*)&jvmClassForName, "LL"},
    {"java/lang/Class", "getName", nullptr, "jvm_cls_getname", (void*)&jvmClassGetName, "LL"},
    {"java/lang/Class", "getSimpleName", nullptr, "jvm_cls_getsimple", (void*)&jvmClassGetSimpleName, "LL"},
    {"java/lang/Class", "toString", nullptr, "jvm_obj_tostring", (void*)&jvmObjectToString, "LL"},
    {"java/lang/Class", "getClass", nullptr, "jvm_obj_getclass", (void*)&jvmObjectGetClass, "LL"},
    // java/lang/Enum
    {"java/lang/Enum", "<init>", nullptr, "jvm_enum_init", (void*)&jvmEnumInit, "VLLI"},
    {"java/lang/Enum", "name", nullptr, "jvm_enum_name", (void*)&jvmEnumName, "LL"},
    {"java/lang/Enum", "toString", nullptr, "jvm_enum_name", (void*)&jvmEnumName, "LL"},
    {"java/lang/Enum", "ordinal", nullptr, "jvm_enum_ord", (void*)&jvmEnumOrdinal, "IL"},
    {"java/lang/Enum", "compareTo", nullptr, "jvm_enum_cmp", (void*)&jvmEnumCompareTo, "ILL"},
    {"java/lang/Enum", "hashCode", nullptr, "jvm_obj_hashcode", (void*)&jvmObjectHashCode, "IL"},
    // java/io/PrintStream
    {"java/io/PrintStream", "print", "Z", "jvm_print_z", (void*)&jvmPrintZ<false>, "VLI"},
    {"java/io/PrintStream", "print", "C", "jvm_print_c", (void*)&jvmPrintC<false>, "VLI"},
    {"java/io/PrintStream", "print", "I", "jvm_print_i", (void*)&jvmPrintI<false>, "VLI"},
    {"java/io/PrintStream", "print", "J", "jvm_print_l", (void*)&jvmPrintL<false>, "VLJ"},
    {"java/io/PrintStream", "print", "F", "jvm_print_f", (void*)&jvmPrintF<false>, "VLF"},
    {"java/io/PrintStream", "print", "D", "jvm_print_d", (void*)&jvmPrintD<false>, "VLD"},
    {"java/io/PrintStream", "print", "L", "jvm_print_obj", (void*)&jvmPrintObj<false>, "VLL"},
    {"java/io/PrintStream", "println", "", "jvm_println_v", (void*)&jvmPrintlnV, "VL"},
    {"java/io/PrintStream", "println", "Z", "jvm_println_z", (void*)&jvmPrintZ<true>, "VLI"},
    {"java/io/PrintStream", "println", "C", "jvm_println_c", (void*)&jvmPrintC<true>, "VLI"},
    {"java/io/PrintStream", "println", "I", "jvm_println_i", (void*)&jvmPrintI<true>, "VLI"},
    {"java/io/PrintStream", "println", "J", "jvm_println_l", (void*)&jvmPrintL<true>, "VLJ"},
    {"java/io/PrintStream", "println", "F", "jvm_println_f", (void*)&jvmPrintF<true>, "VLF"},
    {"java/io/PrintStream", "println", "D", "jvm_println_d", (void*)&jvmPrintD<true>, "VLD"},
    {"java/io/PrintStream", "println", "L", "jvm_println_obj", (void*)&jvmPrintObj<true>, "VLL"},
    {"java/io/PrintStream", "printf", "LL", "jvm_printf", (void*)&jvmPrintf, "LLLL"},
    {"java/io/PrintStream", "format", "LL", "jvm_printf", (void*)&jvmPrintf, "LLLL"},
    // java/lang/String
    {"java/lang/String", "length", nullptr, "jvm_str_len", (void*)&jvmStrLen, "IL"},
    {"java/lang/String", "isEmpty", nullptr, "jvm_str_empty", (void*)&jvmStrIsEmpty, "IL"},
    {"java/lang/String", "charAt", nullptr, "jvm_str_charat", (void*)&jvmStrCharAt, "ILI"},
    {"java/lang/String", "equals", nullptr, "jvm_obj_equals", (void*)&jvmObjectEquals, "ILL"},
    {"java/lang/String", "hashCode", nullptr, "jvm_obj_hashcode", (void*)&jvmObjectHashCode, "IL"},
    {"java/lang/String", "toString", nullptr, "jvm_str_id", (void*)&jvmStrId, "LL"},
    {"java/lang/String", "concat", nullptr, "jvm_str_concat", (void*)&jvmStrConcat, "LLL"},
    {"java/lang/String", "substring", "I", "jvm_str_sub1", (void*)&jvmStrSub1, "LLI"},
    {"java/lang/String", "substring", "II", "jvm_str_sub2", (void*)&jvmStrSub2, "LLII"},
    {"java/lang/String", "indexOf", "I", "jvm_str_idx_c", (void*)&jvmStrIndexOfC, "ILII", 0, true},
    {"java/lang/String", "indexOf", "II", "jvm_str_idx_c", (void*)&jvmStrIndexOfC, "ILII"},
    {"java/lang/String", "indexOf", "L", "jvm_str_idx_s", (void*)&jvmStrIndexOfS, "ILLI", 0, true},
    {"java/lang/String", "indexOf", "LI", "jvm_str_idx_s", (void*)&jvmStrIndexOfS, "ILLI"},
    {"java/lang/String", "lastIndexOf", "I", "jvm_str_lidx_c", (void*)&jvmStrLastIndexOfC, "ILII", INT32_MAX, true},
    {"java/lang/String", "lastIndexOf", "II", "jvm_str_lidx_c", (void*)&jvmStrLastIndexOfC, "ILII"},
    {"java/lang/String", "lastIndexOf", "L", "jvm_str_lidx_s", (void*)&jvmStrLastIndexOfS, "ILL"},
    {"java/lang/String", "startsWith", "L", "jvm_str_starts", (void*)&jvmStrStartsWith, "ILLI", 0, true},
    {"java/lang/String", "startsWith", "LI", "jvm_str_starts", (void*)&jvmStrStartsWith, "ILLI"},
    {"java/lang/String", "endsWith", nullptr, "jvm_str_ends", (void*)&jvmStrEndsWith, "ILL"},
    {"java/lang/String", "trim", nullptr, "jvm_str_trim", (void*)&jvmStrTrim, "LL"},
    {"java/lang/String", "strip", nullptr, "jvm_str_strip", (void*)&jvmStrStrip, "LLI", 0, true},
    {"java/lang/String", "stripLeading", nullptr, "jvm_str_strip", (void*)&jvmStrStrip, "LLI", 1, true},
    {"java/lang/String", "stripTrailing", nullptr, "jvm_str_strip", (void*)&jvmStrStrip, "LLI", 2, true},
    {"java/lang/String", "isBlank", nullptr, "jvm_str_blank", (void*)&jvmStrIsBlank, "IL"},
    {"java/lang/String", "repeat", "I", "jvm_str_repeat", (void*)&jvmStrRepeat, "LLI"},
    {"java/lang/String", "lines", "", "jvm_str_lines", (void*)&jvmStrLines, "LL"},
    {"java/lang/String", "formatted", nullptr, "jvm_str_format", (void*)&jvmStringFormat, "LLL"},
    {"java/lang/String", "contains", nullptr, "jvm_str_contains", (void*)&jvmStrContains, "ILL"},
    {"java/lang/String", "equalsIgnoreCase", nullptr, "jvm_str_eqic", (void*)&jvmStrEqualsIgnoreCase, "ILL"},
    {"java/lang/String", "getBytes", "", "jvm_str_bytes", (void*)&jvmStrGetBytes, "LL"},
    {"java/lang/String", "toLowerCase", nullptr, "jvm_str_case", (void*)&jvmStrToCase, "LLI", 0, true},
    {"java/lang/String", "toUpperCase", nullptr, "jvm_str_case", (void*)&jvmStrToCase, "LLI", 1, true},
    {"java/lang/String", "replace", "CC", "jvm_str_repc", (void*)&jvmStrReplaceC, "LLII"},
    {"java/lang/String", "replace", "LL", "jvm_str_reps", (void*)&jvmStrReplaceS, "LLLL"},
    {"java/lang/String", "split", nullptr, "jvm_str_split", (void*)&jvmStrSplit, "LLL"},
    {"java/lang/String", "toCharArray", nullptr, "jvm_str_chars", (void*)&jvmStrToCharArray, "LL"},
    {"java/lang/String", "compareTo", nullptr, "jvm_str_cmp", (void*)&jvmStrCompareTo, "ILL"},
    {"java/lang/String", "format", nullptr, "jvm_str_format", (void*)&jvmStringFormat, "LLL"},
    {"java/lang/String", "valueOf", "Z", "jvm_str_valz", (void*)&jvmStrValZ, "LI"},
    {"java/lang/String", "valueOf", "C", "jvm_str_valc", (void*)&jvmStrValC, "LI"},
    {"java/lang/String", "valueOf", "I", "jvm_str_vali", (void*)&jvmStrValI, "LI"},
    {"java/lang/String", "valueOf", "J", "jvm_str_vall", (void*)&jvmStrValL, "LJ"},
    {"java/lang/String", "valueOf", "F", "jvm_str_valf", (void*)&jvmStrValF, "LF"},
    {"java/lang/String", "valueOf", "D", "jvm_str_vald", (void*)&jvmStrValD, "LD"},
    {"java/lang/String", "valueOf", "[", "jvm_str_valchars", (void*)&jvmStrValChars, "LL"},
    {"java/lang/String", "valueOf", "L", "jvm_str_valobj", (void*)&jvmStrValObj, "LL"},
    // java/lang/StringBuilder (+ StringBuffer)
    {"java/lang/StringBuilder", "<init>", "", "jvm_sb_initempty", (void*)&jvmSbInitEmpty, "VL"},
    {"java/lang/StringBuilder", "<init>", "I", "jvm_sb_initcap", (void*)&jvmSbInitCap, "VLI"},
    {"java/lang/StringBuilder", "<init>", "L", "jvm_sb_initstr", (void*)&jvmSbInitStr, "LLL"},
    {"java/lang/StringBuilder", "append", "Z", "jvm_sb_appz", (void*)&jvmSbAppendZ, "LLI"},
    {"java/lang/StringBuilder", "append", "C", "jvm_sb_appc", (void*)&jvmSbAppendC, "LLI"},
    {"java/lang/StringBuilder", "append", "I", "jvm_sb_appi", (void*)&jvmSbAppendI, "LLI"},
    {"java/lang/StringBuilder", "append", "J", "jvm_sb_appl", (void*)&jvmSbAppendL, "LLJ"},
    {"java/lang/StringBuilder", "append", "F", "jvm_sb_appf", (void*)&jvmSbAppendF, "LLF"},
    {"java/lang/StringBuilder", "append", "D", "jvm_sb_appd", (void*)&jvmSbAppendD, "LLD"},
    {"java/lang/StringBuilder", "append", "[", "jvm_sb_appchars", (void*)&jvmSbAppendChars, "LLL"},
    {"java/lang/StringBuilder", "append", "L", "jvm_sb_appobj", (void*)&jvmSbAppendObj, "LLL"},
    {"java/lang/StringBuilder", "toString", nullptr, "jvm_sb_tostr", (void*)&jvmSbToString, "LL"},
    {"java/lang/StringBuilder", "length", nullptr, "jvm_sb_len", (void*)&jvmSbLen, "IL"},
    {"java/lang/StringBuilder", "setLength", nullptr, "jvm_sb_setlen", (void*)&jvmSbSetLen, "VLI"},
    {"java/lang/StringBuilder", "charAt", nullptr, "jvm_sb_charat", (void*)&jvmSbCharAt, "ILI"},
    // java/lang/Math (+ StrictMath) transcendentals
    {"java/lang/Math", "sin", nullptr, "jvm_sin", (void*)&jvmSin, "DD"},
    {"java/lang/Math", "cos", nullptr, "jvm_cos", (void*)&jvmCos, "DD"},
    {"java/lang/Math", "tan", nullptr, "jvm_tan", (void*)&jvmTan, "DD"},
    {"java/lang/Math", "pow", nullptr, "jvm_pow", (void*)&jvmPow, "DDD"},
    {"java/lang/Math", "log", nullptr, "jvm_log", (void*)&jvmLog, "DD"},
    {"java/lang/Math", "exp", nullptr, "jvm_exp", (void*)&jvmExp, "DD"},
    {"java/lang/Math", "atan2", nullptr, "jvm_atan2", (void*)&jvmAtan2, "DDD"},
    {"java/lang/Math", "round", "F", "jvm_round_f", (void*)&jvmMathRoundF, "IF"},
    {"java/lang/Math", "round", "D", "jvm_round_d", (void*)&jvmMathRoundD, "JD"},
    // java/util/Arrays
    {"java/util/Arrays", "fill", "@([BB)V", "jvm_fill_b", (void*)&jvmArraysFill<uint8_t, int32_t>, "VLI"},
    {"java/util/Arrays", "fill", "@([ZZ)V", "jvm_fill_b", (void*)&jvmArraysFill<uint8_t, int32_t>, "VLI"},
    {"java/util/Arrays", "fill", "@([CC)V", "jvm_fill_s", (void*)&jvmArraysFill<uint16_t, int32_t>, "VLI"},
    {"java/util/Arrays", "fill", "@([SS)V", "jvm_fill_s", (void*)&jvmArraysFill<uint16_t, int32_t>, "VLI"},
    {"java/util/Arrays", "fill", "@([II)V", "jvm_fill_i", (void*)&jvmArraysFill<int32_t, int32_t>, "VLI"},
    {"java/util/Arrays", "fill", "@([JJ)V", "jvm_fill_l", (void*)&jvmArraysFill<int64_t, int64_t>, "VLJ"},
    {"java/util/Arrays", "fill", "@([FF)V", "jvm_fill_f", (void*)&jvmArraysFill<float, float>, "VLF"},
    {"java/util/Arrays", "fill", "@([DD)V", "jvm_fill_d", (void*)&jvmArraysFill<double, double>, "VLD"},
    {"java/util/Arrays", "fill", "[L", "jvm_fill_ref", (void*)&jvmArraysFill<void*, void*>, "VLL"},
    {"java/util/Arrays", "fill", "@([BIIB)V", "jvm_fill_rb", (void*)&jvmArraysFillRange<uint8_t, int32_t>, "VLIII"},
    {"java/util/Arrays", "fill", "@([ZIIZ)V", "jvm_fill_rb", (void*)&jvmArraysFillRange<uint8_t, int32_t>, "VLIII"},
    {"java/util/Arrays", "fill", "@([IIII)V", "jvm_fill_ri", (void*)&jvmArraysFillRange<int32_t, int32_t>, "VLIII"},
    {"java/util/Arrays", "fill", "@([DIID)V", "jvm_fill_rd", (void*)&jvmArraysFillRange<double, double>, "VLIID"},
    {"java/util/Arrays", "copyOf", "[I", "jvm_arr_copyof", (void*)&jvmArraysCopyOf, "LLI"},
    {"java/util/Arrays", "sort", "@([I)V", "jvm_sort_i", (void*)&jvmArraysSort<int32_t>, "VL"},
    {"java/util/Arrays", "sort", "@([III)V", "jvm_sort_ri", (void*)&jvmArraysSortRange<int32_t>, "VLII"},
    {"java/util/Arrays", "sort", "@([J)V", "jvm_sort_l", (void*)&jvmArraysSort<int64_t>, "VL"},
    {"java/util/Arrays", "sort", "@([D)V", "jvm_sort_d", (void*)&jvmArraysSort<double>, "VL"},
    {"java/util/Arrays", "sort", "@([F)V", "jvm_sort_f", (void*)&jvmArraysSort<float>, "VL"},
    {"java/util/Arrays", "sort", "@([C)V", "jvm_sort_c", (void*)&jvmArraysSort<uint16_t>, "VL"},
    {"java/util/Arrays", "sort", "@([B)V", "jvm_sort_b", (void*)&jvmArraysSort<int8_t>, "VL"},
    {"java/util/Arrays", "sort", "@([S)V", "jvm_sort_s", (void*)&jvmArraysSort<int16_t>, "VL"},
    {"java/util/Arrays", "equals", nullptr, "jvm_arr_eq", (void*)&jvmArraysEquals, "ILL"},
    {"java/util/Arrays", "toString", nullptr, "jvm_arr_tostr", (void*)&jvmArraysToString, "LL"},
    // java/util/ArrayList
    {"java/util/ArrayList", "<init>", "", "jvm_al_init", (void*)&jvmAlInit, "VLI", 0, true},
    {"java/util/ArrayList", "<init>", "I", "jvm_al_init", (void*)&jvmAlInit, "VLI"},
    {"java/util/ArrayList", "add", "L", "jvm_al_add", (void*)&jvmAlAdd, "ILL"},
    {"java/util/ArrayList", "add", "IL", "jvm_al_addat", (void*)&jvmAlAddAt, "VLIL"},
    {"java/util/ArrayList", "get", nullptr, "jvm_al_get", (void*)&jvmAlGet, "LLI"},
    {"java/util/ArrayList", "set", nullptr, "jvm_al_set", (void*)&jvmAlSet, "LLIL"},
    {"java/util/ArrayList", "size", nullptr, "jvm_al_size", (void*)&jvmAlSize, "IL"},
    {"java/util/ArrayList", "isEmpty", nullptr, "jvm_al_empty", (void*)&jvmAlIsEmpty, "IL"},
    {"java/util/ArrayList", "clear", nullptr, "jvm_al_clear", (void*)&jvmAlClear, "VL"},
    {"java/util/ArrayList", "remove", "I", "jvm_al_remat", (void*)&jvmAlRemoveAt, "LLI"},
    {"java/util/ArrayList", "remove", "L", "jvm_al_remobj", (void*)&jvmAlRemoveObj, "ILL"},
    {"java/util/ArrayList", "contains", nullptr, "jvm_al_cont", (void*)&jvmAlContains, "ILL"},
    {"java/util/ArrayList", "indexOf", nullptr, "jvm_al_idxof", (void*)&jvmAlIndexOf, "ILL"},
    {"java/util/ArrayList", "toArray", "", "jvm_al_toarr", (void*)&jvmAlToArray, "LL"},
    {"java/util/ArrayList", "toArray", "[", "jvm_al_toarrt", (void*)&jvmAlToArrayT, "LLL"},
    {"java/util/ArrayList", "iterator", nullptr, "jvm_al_itr", (void*)&jvmAlIterator, "LL"},
    // java/util/List (+ UnmodifiableList, Set, Collection, Iterable)
    {"java/util/List", "add", "L", "jvm_list_add", (void*)&jvmListAdd, "ILL"},
    {"java/util/List", "add", "IL", "jvm_list_addat", (void*)&jvmListAddAt, "VLIL"},
    {"java/util/List", "get", nullptr, "jvm_list_get", (void*)&jvmListGet, "LLI"},
    {"java/util/List", "set", nullptr, "jvm_list_set", (void*)&jvmListSet, "LLIL"},
    {"java/util/List", "size", nullptr, "jvm_list_size", (void*)&jvmListSize, "IL"},
    {"java/util/List", "isEmpty", nullptr, "jvm_list_empty", (void*)&jvmListIsEmpty, "IL"},
    {"java/util/List", "clear", nullptr, "jvm_list_clear", (void*)&jvmListClear, "VL"},
    {"java/util/List", "remove", "I", "jvm_list_remat", (void*)&jvmListRemoveAt, "LLI"},
    {"java/util/List", "remove", "L", "jvm_list_remobj", (void*)&jvmListRemoveObj, "ILL"},
    {"java/util/List", "contains", nullptr, "jvm_list_cont", (void*)&jvmListContains, "ILL"},
    {"java/util/List", "indexOf", nullptr, "jvm_list_idxof", (void*)&jvmListIndexOf, "ILL"},
    {"java/util/List", "iterator", nullptr, "jvm_list_itr", (void*)&jvmListIterator, "LL"},
    // java/util/Iterator (+ ArrayList$Itr)
    {"java/util/Iterator", "hasNext", nullptr, "jvm_itr_has", (void*)&jvmItrHasNext, "IL"},
    {"java/util/Iterator", "next", nullptr, "jvm_itr_next", (void*)&jvmItrNext, "LL"},
    // java/util/HashMap
    {"java/util/HashMap", "<init>", "", "jvm_hm_init", (void*)&jvmHmInit, "VLI", 0, true},
    {"java/util/HashMap", "<init>", "I", "jvm_hm_init", (void*)&jvmHmInit, "VLI"},
    {"java/util/HashMap", "put", nullptr, "jvm_hm_put", (void*)&jvmHmPut, "LLLL"},
    {"java/util/HashMap", "get", nullptr, "jvm_hm_get", (void*)&jvmHmGet, "LLL"},
    {"java/util/HashMap", "getOrDefault", nullptr, "jvm_hm_getdef", (void*)&jvmHmGetOrDefault, "LLLL"},
    {"java/util/HashMap", "containsKey", nullptr, "jvm_hm_has", (void*)&jvmHmContainsKey, "ILL"},
    {"java/util/HashMap", "remove", nullptr, "jvm_hm_rem", (void*)&jvmHmRemove, "LLL"},
    {"java/util/HashMap", "size", nullptr, "jvm_hm_size", (void*)&jvmHmSize, "IL"},
    {"java/util/HashMap", "isEmpty", nullptr, "jvm_hm_empty", (void*)&jvmHmIsEmpty, "IL"},
    {"java/util/HashMap", "clear", nullptr, "jvm_hm_clear", (void*)&jvmHmClear, "VL"},
    {"java/util/HashMap", "keySet", nullptr, "jvm_hm_keys", (void*)&jvmHmKeySet, "LL"},
    {"java/util/HashMap", "values", nullptr, "jvm_hm_vals", (void*)&jvmHmValues, "LL"},
    // java/util/Map
    {"java/util/Map", "put", nullptr, "jvm_map_put", (void*)&jvmMapPut, "LLLL"},
    {"java/util/Map", "get", nullptr, "jvm_map_get", (void*)&jvmMapGet, "LLL"},
    {"java/util/Map", "getOrDefault", nullptr, "jvm_map_getdef", (void*)&jvmMapGetOrDefault, "LLLL"},
    {"java/util/Map", "containsKey", nullptr, "jvm_map_has", (void*)&jvmMapContainsKey, "ILL"},
    {"java/util/Map", "remove", nullptr, "jvm_map_rem", (void*)&jvmMapRemove, "LLL"},
    {"java/util/Map", "size", nullptr, "jvm_map_size", (void*)&jvmMapSize, "IL"},
    {"java/util/Map", "isEmpty", nullptr, "jvm_map_empty", (void*)&jvmMapIsEmpty, "IL"},
    {"java/util/Map", "clear", nullptr, "jvm_map_clear", (void*)&jvmMapClear, "VL"},
    {"java/util/Map", "keySet", nullptr, "jvm_map_keys", (void*)&jvmMapKeySet, "LL"},
    {"java/util/Map", "values", nullptr, "jvm_map_vals", (void*)&jvmMapValues, "LL"},
    // java/util/HashSet
    {"java/util/HashSet", "<init>", "", "jvm_hs_init", (void*)&jvmHsInit, "VLI", 16, true},
    {"java/util/HashSet", "<init>", "I", "jvm_hs_init", (void*)&jvmHsInit, "VLI"},
    {"java/util/HashSet", "add", nullptr, "jvm_hs_add", (void*)&jvmHsAdd, "ILL"},
    {"java/util/HashSet", "contains", nullptr, "jvm_hs_cont", (void*)&jvmHsContains, "ILL"},
    {"java/util/HashSet", "remove", nullptr, "jvm_hs_rem", (void*)&jvmHsRemove, "ILL"},
    {"java/util/HashSet", "size", nullptr, "jvm_hs_size", (void*)&jvmHsSize, "IL"},
    {"java/util/HashSet", "isEmpty", nullptr, "jvm_hs_empty", (void*)&jvmHsIsEmpty, "IL"},
    {"java/util/HashSet", "clear", nullptr, "jvm_hs_clear", (void*)&jvmHsClear, "VL"},
    {"java/util/HashSet", "iterator", nullptr, "jvm_hs_itr", (void*)&jvmHsIterator, "LL"},
    // java/util/Random
    {"java/util/Random", "<init>", "", "jvm_rng_def", (void*)&jvmRngInitDefault, "VL"},
    {"java/util/Random", "<init>", "J", "jvm_rng_seed", (void*)&jvmRngSetSeed, "VLJ"},
    {"java/util/Random", "setSeed", nullptr, "jvm_rng_seed", (void*)&jvmRngSetSeed, "VLJ"},
    {"java/util/Random", "nextInt", "", "jvm_rng_int", (void*)&jvmRngNextInt, "IL"},
    {"java/util/Random", "nextInt", "I", "jvm_rng_intb", (void*)&jvmRngNextIntBound, "ILI"},
    {"java/util/Random", "nextLong", nullptr, "jvm_rng_long", (void*)&jvmRngNextLong, "JL"},
    {"java/util/Random", "nextDouble", nullptr, "jvm_rng_dbl", (void*)&jvmRngNextDouble, "DL"},
    {"java/util/Random", "nextFloat", nullptr, "jvm_rng_flt", (void*)&jvmRngNextFloat, "FL"},
    {"java/util/Random", "nextBoolean", nullptr, "jvm_rng_bool", (void*)&jvmRngNextBool, "IL"},
    // java/lang/System
    {"java/lang/System", "arraycopy", nullptr, "jvm_arraycopy", (void*)&jvmArrayCopy, "VLILII"},
    {"java/lang/System", "nanoTime", nullptr, "jvm_nanotime", (void*)&jvmNanoTime, "J"},
    {"java/lang/System", "currentTimeMillis", nullptr, "jvm_currenttimemillis", (void*)&jvmCurrentTimeMillis, "J"},
    // Boxed primitives
    {"java/lang/Integer", "parseInt", nullptr, "jvm_parse_i", (void*)&jvmParseInt, "IL"},
    {"java/lang/Integer", "valueOf", "I", "jvm_box_i", (void*)&jvmBoxInt, "LI"},
    {"java/lang/Integer", "intValue", nullptr, "jvm_unbox_i", (void*)&jvmUnboxInt, "IL"},
    {"java/lang/Integer", "toString", "I", "jvm_str_vali", (void*)&jvmStrValI, "LI"},
    {"java/lang/Long", "parseLong", nullptr, "jvm_parse_l", (void*)&jvmParseLong, "JL"},
    {"java/lang/Long", "valueOf", "J", "jvm_box_l", (void*)&jvmBoxLong, "LJ"},
    {"java/lang/Long", "longValue", nullptr, "jvm_unbox_l", (void*)&jvmUnboxLong, "JL"},
    {"java/lang/Long", "toString", "J", "jvm_str_vall", (void*)&jvmStrValL, "LJ"},
    {"java/lang/Double", "parseDouble", nullptr, "jvm_parse_d", (void*)&jvmParseDouble, "DL"},
    {"java/lang/Double", "valueOf", "D", "jvm_box_d", (void*)&jvmBoxDouble, "LD"},
    {"java/lang/Double", "doubleValue", nullptr, "jvm_unbox_d", (void*)&jvmUnboxDouble, "DL"},
    {"java/lang/Double", "toString", "D", "jvm_str_vald", (void*)&jvmStrValD, "LD"},
    {"java/lang/Float", "valueOf", "F", "jvm_box_f", (void*)&jvmBoxFloat, "LF"},
    {"java/lang/Float", "floatValue", nullptr, "jvm_unbox_f", (void*)&jvmUnboxFloat, "FL"},
    {"java/lang/Boolean", "valueOf", "Z", "jvm_box_z", (void*)&jvmBoxBool, "LI"},
    {"java/lang/Boolean", "booleanValue", nullptr, "jvm_unbox_z", (void*)&jvmUnboxBool, "IL"},
    {"java/lang/Character", "valueOf", "C", "jvm_box_c", (void*)&jvmBoxChar, "LI"},
    {"java/lang/Character", "charValue", nullptr, "jvm_unbox_c", (void*)&jvmUnboxChar, "IL"},
    {"java/lang/Byte", "valueOf", "B", "jvm_box_b", (void*)&jvmBoxByte, "LI"},
    {"java/lang/Byte", "byteValue", nullptr, "jvm_unbox_b", (void*)&jvmUnboxByte, "IL"},
    {"java/lang/Short", "valueOf", "S", "jvm_box_s", (void*)&jvmBoxShort, "LI"},
    {"java/lang/Short", "shortValue", nullptr, "jvm_unbox_s", (void*)&jvmUnboxShort, "IL"},
    // java/math/BigInteger
    {"java/math/BigInteger", "valueOf", nullptr, "jvm_bi_valof", (void*)&jvmBigIntValueOf, "LJ"},
    {"java/math/BigInteger", "add", nullptr, "jvm_bi_add", (void*)&jvmBigIntAdd, "LLL"},
    {"java/math/BigInteger", "subtract", nullptr, "jvm_bi_sub", (void*)&jvmBigIntSub, "LLL"},
    {"java/math/BigInteger", "multiply", nullptr, "jvm_bi_mul", (void*)&jvmBigIntMul, "LLL"},
    {"java/math/BigInteger", "divide", nullptr, "jvm_bi_div", (void*)&jvmBigIntDiv, "LLL"},
    {"java/math/BigInteger", "remainder", nullptr, "jvm_bi_rem", (void*)&jvmBigIntRem, "LLL"},
    {"java/math/BigInteger", "mod", nullptr, "jvm_bi_mod", (void*)&jvmBigIntMod, "LLL"},
    {"java/math/BigInteger", "pow", nullptr, "jvm_bi_pow", (void*)&jvmBigIntPow, "LLI"},
    {"java/math/BigInteger", "gcd", nullptr, "jvm_bi_gcd", (void*)&jvmBigIntGcd, "LLL"},
    {"java/math/BigInteger", "negate", nullptr, "jvm_bi_neg", (void*)&jvmBigIntNegate, "LL"},
    {"java/math/BigInteger", "abs", nullptr, "jvm_bi_abs", (void*)&jvmBigIntAbs, "LL"},
    {"java/math/BigInteger", "compareTo", nullptr, "jvm_bi_cmp", (void*)&jvmBigIntCompareTo, "ILL"},
    {"java/math/BigInteger", "equals", nullptr, "jvm_obj_equals", (void*)&jvmObjectEquals, "ILL"},
    {"java/math/BigInteger", "hashCode", nullptr, "jvm_bi_hash", (void*)&jvmBigIntHashCode, "IL"},
    {"java/math/BigInteger", "longValue", nullptr, "jvm_bi_long", (void*)&jvmBigIntLongValue, "JL"},
};

static std::string_view normBuiltinCls(std::string_view cn) {
  if (cn == "java/lang/StringBuffer")
    return "java/lang/StringBuilder";
  if (cn == "java/lang/StrictMath")
    return "java/lang/Math";
  if (cn == "java/util/Collections$UnmodifiableList" || cn == "java/util/Set" ||
      cn == "java/util/Collection" || cn == "java/lang/Iterable")
    return "java/util/List";
  if (cn == "java/util/ArrayList$Itr")
    return "java/util/Iterator";
  return cn;
}

static bool matchBuiltinParams(const char* pat, const std::string& md, const std::vector<char>& pRaw) {
  if (!pat)
    return true;
  if (pat[0] == '@')
    return md == (pat + 1);
  size_t n = strlen(pat);
  if (n != pRaw.size())
    return false;
  for (size_t i = 0; i < n; i++) {
    char w = pat[i], h = pRaw[i];
    if (w == h)
      continue;
    if (w == 'I' && (h == 'B' || h == 'S'))
      continue;
    if (w == 'L' && h == '[')
      continue;
    return false;
  }
  return true;
}

static const BuiltinDesc* findBuiltinDesc(const std::string& cn, const std::string& mn,
                                          const std::string& md, const std::vector<char>& pRaw) {
  if (cn.size() < 5 || std::string_view(cn).substr(0, 5) != "java/")
    return nullptr;
  struct ClsRange {
    std::string_view cls;
    uint16_t beg, end;
  };
  static const std::vector<ClsRange> kRanges = []() {
    std::vector<ClsRange> r;
    for (size_t i = 0; i < countof(kBuiltinDescs);) {
      std::string_view c = kBuiltinDescs[i].cls;
      size_t j = i + 1;
      while (j < countof(kBuiltinDescs) && c == kBuiltinDescs[j].cls)
        j++;
      r.push_back({c, (uint16_t)i, (uint16_t)j});
      i = j;
    }
    std::sort(r.begin(), r.end(), [](const ClsRange& a, const ClsRange& b) { return a.cls < b.cls; });
    return r;
  }();
  std::string_view nc = normBuiltinCls(cn);
  auto it = std::lower_bound(kRanges.begin(), kRanges.end(), nc, [](const ClsRange& a, std::string_view k) { return a.cls < k; });
  if (it == kRanges.end() || it->cls != nc)
    return nullptr;
  for (uint16_t i = it->beg; i < it->end; i++) {
    const BuiltinDesc& d = kBuiltinDescs[i];
    if (mn == d.method && matchBuiltinParams(d.pMatch, md, pRaw))
      return &d;
  }
  return nullptr;
}

static void callBuiltinInterp(const BuiltinDesc& d, const std::vector<JVal>& ca, JVal& out) {
  uint64_t args[6] = {};
  int32_t nargs = (int32_t)ca.size();
  for (int32_t i = 0; i < nargs && i < 6; i++)
    args[i] = ca[(size_t)i].u;
  if (d.hasDefArg && nargs < 6)
    args[nargs++] = (uint64_t)(int64_t)d.defArg;
  uint64_t raw = invokeHostRaw(d.fn, args, nargs, sigToCode(d.sig));
  switch (d.sig[0]) {
  case 'I': out = JVal::ofInt((int32_t)raw); break;
  case 'J': out = JVal::ofLong((int64_t)raw); break;
  case 'F': out = JVal{(uint32_t)raw, JT_FLOAT}; break;
  case 'D': out = JVal{raw, JT_DOUBLE}; break;
  case 'L': out = JVal::ofRef((void*)(uintptr_t)raw); break;
  default: break;
  }
}

// Shared JVM operand-stack manipulation for opcodes 0x57..0x5f (pop..swap).
template <typename T, typename Cat2Fn>
static void applyStackOp(uint8_t op, std::vector<T>& stk, Cat2Fn&& isC2) {
  auto pop = [&]() {
    T v = stk.back();
    stk.pop_back();
    return v;
  };
  switch (op) {
  case 0x57: pop(); break;
  case 0x58:
    if (!isC2(pop()))
      pop();
    break;
  case 0x59: stk.push_back(stk.back()); break;
  case 0x5a: {
    T a = pop(), b = pop();
    stk.push_back(a);
    stk.push_back(b);
    stk.push_back(a);
    break;
  }
  case 0x5b: {
    T v1 = pop(), v2 = pop();
    if (isC2(v2)) {
      stk.push_back(v1);
      stk.push_back(v2);
      stk.push_back(v1);
    } else {
      T v3 = pop();
      stk.push_back(v1);
      stk.push_back(v3);
      stk.push_back(v2);
      stk.push_back(v1);
    }
    break;
  }
  case 0x5c:
    if (isC2(stk.back()))
      stk.push_back(stk.back());
    else {
      T a = stk[stk.size() - 1], b = stk[stk.size() - 2];
      stk.push_back(b);
      stk.push_back(a);
    }
    break;
  case 0x5d: {
    T v1 = pop(), v2 = pop();
    if (isC2(v1)) {
      stk.push_back(v1);
      stk.push_back(v2);
      stk.push_back(v1);
    } else {
      T v3 = pop();
      stk.push_back(v2);
      stk.push_back(v1);
      stk.push_back(v3);
      stk.push_back(v2);
      stk.push_back(v1);
    }
    break;
  }
  case 0x5e: {
    T v1 = pop(), v2 = pop();
    if (isC2(v1)) {
      if (isC2(v2)) {
        stk.push_back(v1);
        stk.push_back(v2);
        stk.push_back(v1);
      } else {
        T v3 = pop();
        stk.push_back(v1);
        stk.push_back(v3);
        stk.push_back(v2);
        stk.push_back(v1);
      }
    } else {
      T v3 = pop();
      if (isC2(v3)) {
        stk.push_back(v2);
        stk.push_back(v1);
        stk.push_back(v3);
        stk.push_back(v2);
        stk.push_back(v1);
      } else {
        T v4 = pop();
        stk.push_back(v2);
        stk.push_back(v1);
        stk.push_back(v4);
        stk.push_back(v3);
        stk.push_back(v2);
        stk.push_back(v1);
      }
    }
    break;
  }
  case 0x5f: std::swap(stk[stk.size() - 1], stk[stk.size() - 2]); break;
  }
}

// Shared StringConcatFactory recipe parser (used by both interpreter and JIT).
template <typename EmitArg, typename EmitLit>
static void parseConcatRecipe(const JClass& cls, const BootstrapMethod& bm, const std::string& bNm,
                              size_t nargs, EmitArg&& emitArg, EmitLit&& emitLit) {
  if (bNm == "makeConcatWithConstants" && !bm.args.empty()) {
    std::string recipe = cls.utf8((uint16_t)cls.cp[bm.args[0]].u1);
    std::string lit;
    size_t ai = 0, ci = 1;
    for (char ch : recipe) {
      if (ch == '\x01' && ai < nargs) {
        if (!lit.empty()) {
          emitLit(lit);
          lit.clear();
        }
        emitArg(ai++);
      } else if (ch == '\x02' && ci < bm.args.size()) {
        if (!lit.empty()) {
          emitLit(lit);
          lit.clear();
        }
        const CpEntry& ce = cls.cp[bm.args[ci++]];
        if (ce.tag == CP_String)
          emitLit(cls.utf8((uint16_t)ce.u1));
        else if (ce.tag == CP_Integer)
          emitLit(std::to_string((int32_t)ce.i64));
        else if (ce.tag == CP_Long)
          emitLit(std::to_string((long long)ce.i64));
        else if (ce.tag == CP_Float)
          emitLit(javaFloatToString(ce.f32));
        else if (ce.tag == CP_Double)
          emitLit(javaDoubleToString(ce.f64));
      } else
        lit.push_back(ch);
    }
    if (!lit.empty())
      emitLit(lit);
  } else {
    for (size_t ai = 0; ai < nargs; ai++)
      emitArg(ai);
  }
}

// --- Built-in JDK Call Dispatch (Interpreter) ---

__attribute__((noinline)) static bool tryBuiltinStreamAndColl(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                                                              const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  if (cn == "java/util/Arrays") {
    if (mn == "stream") {
      JHeader* arr = (JHeader*)ca[0].p();
      if (!arr)
        jvmThrowNew("java/lang/NullPointerException", "");
      int64_t lo = pRaw.size() >= 3 ? ca[1].i() : 0;
      int64_t hi = pRaw.size() >= 3 ? ca[2].i() : arr->len;
      uint32_t hk = heapKind(arr);
      if (hk == 10)
        return out = JVal::ofRef(makeStream(SOP_ARR_INT, SE_INT, nullptr, arr, nullptr, nullptr, lo, hi)), true;
      if (hk == 11)
        return out = JVal::ofRef(makeStream(SOP_ARR_LONG, SE_LONG, nullptr, arr, nullptr, nullptr, lo, hi)), true;
      if (hk == 7)
        return out = JVal::ofRef(makeStream(SOP_ARR_DBL, SE_DBL, nullptr, arr, nullptr, nullptr, lo, hi)), true;
      return out = JVal::ofRef(makeStream(SOP_ARR_REF, SE_REF, nullptr, arr, nullptr, nullptr, lo, hi)), true;
    }
    if (mn == "asList") {
      JHeader* arr = (JHeader*)ca[0].p();
      if (!arr)
        jvmThrowNew("java/lang/NullPointerException", "");
      JHeader* al = jvmNewObjRaw(rt.clsArrayList);
      jvmAlInit(al, arr->len);
      void** el = (void**)(arr + 1);
      for (int32_t i = 0; i < arr->len; i++)
        jvmAlAdd(al, el[i]);
      return out = JVal::ofRef(al), true;
    }
    return false;
  }
  if (cn == "java/util/List" || cn == "java/util/Set" || cn == "java/util/Collection" || cn == "java/lang/Iterable" ||
      cn == "java/util/ArrayList" || cn == "java/util/Collections$UnmodifiableList" || cn == "java/util/Collections$UnmodifiableSet" ||
      cn == "java/util/HashSet") {
    if (mn == "of" && (cn == "java/util/List" || cn == "java/util/Set")) {
      std::vector<void*> items;
      if (pRaw.size() == 1 && pRaw[0] == '[') {
        JHeader* arr = (JHeader*)ca[0].p();
        if (!arr)
          jvmThrowNew("java/lang/NullPointerException", "");
        void** el = (void**)(arr + 1);
        for (int32_t i = 0; i < arr->len; i++) {
          if (!el[i])
            jvmThrowNew("java/lang/NullPointerException", "null element");
          items.push_back(el[i]);
        }
      } else {
        for (size_t i = 0; i < ca.size(); i++) {
          if (!ca[i].p())
            jvmThrowNew("java/lang/NullPointerException", "null element");
          items.push_back(ca[i].p());
        }
      }
      if (cn == "java/util/List") {
        JHeader* al = jvmNewObjRaw(rt.clsArrayList);
        jvmAlInit(al, (int32_t)items.size());
        for (void* e : items)
          jvmAlAdd(al, e);
        JHeader* ul = jvmNewObjRaw(rt.clsUnmodList);
        memcpy(ul + 1, &al, sizeof(al));
        return out = JVal::ofRef(ul), true;
      }
      JHeader* hs = jvmNewObjRaw(rt.clsHashSet);
      jvmHsInit(hs, std::max<int32_t>(16, (int32_t)items.size() * 2));
      for (void* e : items)
        if (!jvmHsAdd(hs, e))
          jvmThrowNew("java/lang/IllegalArgumentException", "duplicate element");
      JHeader* us = jvmNewObjRaw(rt.clsUnmodSet);
      memcpy(us + 1, &hs, sizeof(hs));
      return out = JVal::ofRef(us), true;
    }
    if (mn == "stream")
      return out = JVal::ofRef(jvmStreamFromRefArray(jvmCollectionToRefArray(ca[0].p()))), true;
    if (mn == "sort" && pRaw.size() == 1)
      return jvmCollectionsSort(ca[0].p(), ca[1].p()), true;
    if (mn == "forEach" && pRaw.size() == 1)
      return jvmListForEach(ca[0].p(), ca[1].p()), true;
    if (mn == "removeIf" && pRaw.size() == 1)
      return out = JVal::ofInt(jvmCollRemoveIf(ca[0].p(), ca[1].p())), true;
    if (mn == "replaceAll" && pRaw.size() == 1)
      return jvmListReplaceAll(ca[0].p(), ca[1].p()), true;
    if (mn == "toArray") {
      JHeader* arr = jvmCollectionToRefArray(ca[0].p());
      if (pRaw.size() == 1) {
        JHeader* target = (JHeader*)ca[1].p();
        JClass* ac = target && target->cls ? target->cls : rt.resolveArrayClass("[Ljava/lang/Object;");
        JHeader* dst = (target && target->len >= arr->len) ? target : (JHeader*)jvmNewRefArray(ac, arr->len);
        if (arr->len > 0)
          memcpy(dst + 1, arr + 1, (size_t)arr->len * sizeof(void*));
        if (dst->len > arr->len)
          ((void**)(dst + 1))[arr->len] = nullptr;
        return out = JVal::ofRef(dst), true;
      }
      return out = JVal::ofRef(arr), true;
    }
    if (mn == "addAll" && pRaw.size() == 1) {
      void* itr = jvmListIterator(ca[1].p());
      int32_t chg = 0;
      while (jvmItrHasNext(itr))
        chg |= jvmListAdd(ca[0].p(), jvmItrNext(itr));
      return out = JVal::ofInt(chg), true;
    }
    return false;
  }
  if (cn == "java/util/Map" || cn == "java/util/HashMap" || cn == "java/util/Collections$UnmodifiableMap") {
    if (mn == "entry" && pRaw.size() == 2) {
      if (!ca[0].p() || !ca[1].p())
        jvmThrowNew("java/lang/NullPointerException", "");
      return out = JVal::ofRef(makeMapEntry(ca[0].p(), ca[1].p())), true;
    }
    if (mn == "of") {
      JHeader* hm = jvmNewObjRaw(rt.clsHashMap);
      jvmHmInit(hm, std::max<int32_t>(16, (int32_t)ca.size()));
      for (size_t i = 0; i + 1 < ca.size(); i += 2) {
        if (!ca[i].p() || !ca[i + 1].p())
          jvmThrowNew("java/lang/NullPointerException", "");
        if (jvmHmContainsKey(hm, ca[i].p()))
          jvmThrowNew("java/lang/IllegalArgumentException", "duplicate key");
        jvmHmPut(hm, ca[i].p(), ca[i + 1].p());
      }
      JHeader* um = jvmNewObjRaw(rt.clsUnmodMap);
      memcpy(um + 1, &hm, sizeof(hm));
      return out = JVal::ofRef(um), true;
    }
    if (mn == "ofEntries" && pRaw.size() == 1) {
      JHeader* arr = (JHeader*)ca[0].p();
      if (!arr)
        jvmThrowNew("java/lang/NullPointerException", "");
      JHeader* hm = jvmNewObjRaw(rt.clsHashMap);
      jvmHmInit(hm, std::max<int32_t>(16, arr->len * 2));
      JHeader** el = (JHeader**)(arr + 1);
      for (int32_t i = 0; i < arr->len; i++) {
        if (!el[i])
          jvmThrowNew("java/lang/NullPointerException", "");
        JMapEntryFields* ef = (JMapEntryFields*)(el[i] + 1);
        if (!ef->key || !ef->val)
          jvmThrowNew("java/lang/NullPointerException", "");
        if (jvmHmContainsKey(hm, ef->key))
          jvmThrowNew("java/lang/IllegalArgumentException", "duplicate key");
        jvmHmPut(hm, ef->key, ef->val);
      }
      JHeader* um = jvmNewObjRaw(rt.clsUnmodMap);
      memcpy(um + 1, &hm, sizeof(hm));
      return out = JVal::ofRef(um), true;
    }
    if (mn == "putIfAbsent")
      return out = JVal::ofRef(jvmMapPutIfAbsent(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "computeIfAbsent")
      return out = JVal::ofRef(jvmMapComputeIfAbsent(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "merge")
      return out = JVal::ofRef(jvmMapMerge(ca[0].p(), ca[1].p(), ca[2].p(), ca[3].p())), true;
    if (mn == "forEach")
      return jvmMapForEach(ca[0].p(), ca[1].p()), true;
    if (mn == "entrySet")
      return out = JVal::ofRef(jvmMapEntrySet(ca[0].p())), true;
    if (mn == "containsValue") {
      JHeader* vals = (JHeader*)jvmMapValues(ca[0].p());
      return out = JVal::ofInt(jvmListContains(vals, ca[1].p())), true;
    }
    if (cn == "java/util/Collections$UnmodifiableMap") {
      if (mn == "get")
        return out = JVal::ofRef(jvmMapGet(ca[0].p(), ca[1].p())), true;
      if (mn == "getOrDefault")
        return out = JVal::ofRef(jvmMapGetOrDefault(ca[0].p(), ca[1].p(), ca[2].p())), true;
      if (mn == "containsKey")
        return out = JVal::ofInt(jvmMapContainsKey(ca[0].p(), ca[1].p())), true;
      if (mn == "size")
        return out = JVal::ofInt(jvmMapSize(ca[0].p())), true;
      if (mn == "isEmpty")
        return out = JVal::ofInt(jvmMapIsEmpty(ca[0].p())), true;
      if (mn == "keySet")
        return out = JVal::ofRef(jvmMapKeySet(ca[0].p())), true;
      if (mn == "values")
        return out = JVal::ofRef(jvmMapValues(ca[0].p())), true;
      if (mn == "put" || mn == "remove" || mn == "clear")
        jvmThrowNew("java/lang/UnsupportedOperationException", "");
    }
    return false;
  }
  if (cn == "java/util/Map$Entry") {
    JMapEntryFields* ef = (JMapEntryFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getKey")
      return out = JVal::ofRef(ef->key), true;
    if (mn == "getValue")
      return out = JVal::ofRef(ef->val), true;
    if (mn == "setValue")
      jvmThrowNew("java/lang/UnsupportedOperationException", "");
    return false;
  }
  if (cn == "java/util/LinkedHashMap") {
    if (mn == "<init>")
      return jvmLhmInit(ca[0].p(), pRaw.size() >= 1 && pRaw[0] == 'I' ? ca[1].i() : 16), true;
    if (mn == "put")
      return out = JVal::ofRef(jvmLhmPut(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "get")
      return out = JVal::ofRef(jvmLhmGet(ca[0].p(), ca[1].p())), true;
    if (mn == "getOrDefault")
      return out = JVal::ofRef(jvmLhmGetOrDefault(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "containsKey")
      return out = JVal::ofInt(jvmLhmContainsKey(ca[0].p(), ca[1].p())), true;
    if (mn == "remove")
      return out = JVal::ofRef(jvmLhmRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmLhmSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmLhmSize(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "clear")
      return jvmLhmClear(ca[0].p()), true;
    if (mn == "keySet")
      return out = JVal::ofRef(jvmLhmExtractList(ca[0].p(), false)), true;
    if (mn == "values")
      return out = JVal::ofRef(jvmLhmExtractList(ca[0].p(), true)), true;
    return false;
  }
  if (cn == "java/util/LinkedHashSet") {
    if (mn == "<init>") {
      JTreeSetFields* f = (JTreeSetFields*)((JHeader*)ca[0].p() + 1);
      f->map = jvmNewObjRaw(rt.clsLinkedHashMap);
      jvmLhmInit(f->map, pRaw.size() >= 1 && pRaw[0] == 'I' ? ca[1].i() : 16);
      return true;
    }
    if (mn == "add")
      return out = JVal::ofInt(jvmLhsAdd(ca[0].p(), ca[1].p())), true;
    if (mn == "contains")
      return out = JVal::ofInt(jvmLhsContains(ca[0].p(), ca[1].p())), true;
    if (mn == "remove")
      return out = JVal::ofInt(jvmLhsRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmLhsSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmLhsSize(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "clear")
      return jvmLhsClear(ca[0].p()), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmLhsIterator(ca[0].p())), true;
    return false;
  }
  if (cn == "java/util/TreeSet") {
    if (mn == "<init>") {
      JTreeSetFields* f = (JTreeSetFields*)((JHeader*)ca[0].p() + 1);
      f->map = jvmNewObjRaw(rt.clsTreeMap);
      if (pRaw.size() == 1)
        tmBody(f->map)->comparator = (JHeader*)ca[1].p();
      return true;
    }
    if (mn == "add")
      return out = JVal::ofInt(jvmTsAdd(ca[0].p(), ca[1].p())), true;
    if (mn == "contains")
      return out = JVal::ofInt(jvmTsContains(ca[0].p(), ca[1].p())), true;
    if (mn == "remove")
      return out = JVal::ofInt(jvmTsRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmTsSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmTsSize(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "clear")
      return jvmTsClear(ca[0].p()), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmTsIterator(ca[0].p())), true;
    if (mn == "first")
      return out = JVal::ofRef(jvmTmFirstKey(tsMap(ca[0].p()))), true;
    if (mn == "last")
      return out = JVal::ofRef(jvmTmLastKey(tsMap(ca[0].p()))), true;
    return false;
  }
  if (cn == "java/util/BitSet") {
    if (mn == "<init>") {
      int32_t nb = pRaw.size() == 1 ? ca[1].i() : 64;
      if (nb < 0)
        jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(nb));
      bsEnsureWords(bsBody(ca[0].p()), std::max(1, (nb + 63) >> 6));
      return true;
    }
    if (mn == "set") {
      if (pRaw.size() == 1)
        bsSet(ca[0].p(), ca[1].i(), true);
      else if (pRaw[1] == 'Z')
        bsSet(ca[0].p(), ca[1].i(), ca[2].i() != 0);
      else
        for (int32_t i = ca[1].i(); i < ca[2].i(); i++)
          bsSet(ca[0].p(), i, true);
      return true;
    }
    if (mn == "clear") {
      if (pRaw.empty()) {
        JBitSetFields* b = bsBody(ca[0].p());
        if (b->words)
          memset(b->words + 1, 0, (size_t)b->words->len * 8);
      } else if (pRaw.size() == 1)
        bsSet(ca[0].p(), ca[1].i(), false);
      else
        for (int32_t i = ca[1].i(); i < ca[2].i(); i++)
          bsSet(ca[0].p(), i, false);
      return true;
    }
    if (mn == "flip") {
      int32_t lo = ca[1].i(), hi = pRaw.size() == 2 ? ca[2].i() : (lo + 1);
      for (int32_t i = lo; i < hi; i++)
        bsSet(ca[0].p(), i, !bsGet(ca[0].p(), i));
      return true;
    }
    if (mn == "get")
      return out = JVal::ofInt(bsGet(ca[0].p(), ca[1].i())), true;
    if (mn == "cardinality")
      return out = JVal::ofInt(bsCardinality(ca[0].p())), true;
    if (mn == "length")
      return out = JVal::ofInt(bsLength(ca[0].p())), true;
    if (mn == "size") {
      JBitSetFields* b = bsBody(ca[0].p());
      return out = JVal::ofInt(b->words ? b->words->len * 64 : 0), true;
    }
    if (mn == "isEmpty")
      return out = JVal::ofInt(bsLength(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "nextSetBit")
      return out = JVal::ofInt(bsNextBit(ca[0].p(), ca[1].i(), true)), true;
    if (mn == "nextClearBit")
      return out = JVal::ofInt(bsNextBit(ca[0].p(), ca[1].i(), false)), true;
    if (mn == "and" || mn == "or" || mn == "xor" || mn == "andNot") {
      JBitSetFields *a = bsBody(ca[0].p()), *b = bsBody(ca[1].p());
      int32_t na = a->words ? a->words->len : 0, nb = b->words ? b->words->len : 0;
      if (mn == "or" || mn == "xor") {
        bsEnsureWords(a, nb);
        na = a->words ? a->words->len : 0;
      }
      uint64_t* wa = a->words ? (uint64_t*)(a->words + 1) : nullptr;
      const uint64_t* wb = b->words ? (const uint64_t*)(b->words + 1) : nullptr;
      int32_t common = std::min(na, nb);
      for (int32_t i = 0; i < common; i++)
        if (mn == "and")
          wa[i] &= wb[i];
        else if (mn == "or")
          wa[i] |= wb[i];
        else if (mn == "xor")
          wa[i] ^= wb[i];
        else
          wa[i] &= ~wb[i];
      if (mn == "and")
        for (int32_t i = common; i < na; i++)
          wa[i] = 0;
      return true;
    }
    if (mn == "intersects") {
      JBitSetFields *a = bsBody(ca[0].p()), *b = bsBody(ca[1].p());
      int32_t common = std::min(a->words ? a->words->len : 0, b->words ? b->words->len : 0);
      const uint64_t* wa = a->words ? (const uint64_t*)(a->words + 1) : nullptr;
      const uint64_t* wb = b->words ? (const uint64_t*)(b->words + 1) : nullptr;
      for (int32_t i = 0; i < common; i++)
        if (wa[i] & wb[i])
          return out = JVal::ofInt(1), true;
      return out = JVal::ofInt(0), true;
    }
    return false;
  }
  if (cn == "java/util/Base64") {
    if (mn == "getEncoder" || mn == "getUrlEncoder" || mn == "getMimeEncoder") {
      JHeader* e = jvmNewObjRaw(rt.clsBase64Encoder);
      JBase64EncFields* ef = (JBase64EncFields*)(e + 1);
      ef->isUrl = (mn == "getUrlEncoder") ? 1 : 0;
      ef->doPad = 1;
      return out = JVal::ofRef(e), true;
    }
    if (mn == "getDecoder" || mn == "getUrlDecoder" || mn == "getMimeDecoder") {
      JHeader* d = jvmNewObjRaw(rt.clsBase64Decoder);
      ((JBase64DecFields*)(d + 1))->isUrl = (mn == "getUrlDecoder") ? 1 : 0;
      return out = JVal::ofRef(d), true;
    }
    return false;
  }
  if (cn == "java/util/Base64$Encoder") {
    JBase64EncFields* ef = (JBase64EncFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "withoutPadding") {
      JHeader* e = jvmNewObjRaw(rt.clsBase64Encoder);
      JBase64EncFields* nf = (JBase64EncFields*)(e + 1);
      nf->isUrl = ef->isUrl;
      nf->doPad = 0;
      return out = JVal::ofRef(e), true;
    }
    if (mn == "encodeToString" || mn == "encode") {
      JHeader* arr = (JHeader*)ca[1].p();
      if (!arr)
        jvmThrowNew("java/lang/NullPointerException", "");
      std::string enc = base64EncodeBytes((const uint8_t*)(arr + 1), (size_t)arr->len, ef->isUrl != 0, ef->doPad != 0);
      if (mn == "encodeToString")
        return out = JVal::ofRef(jvmNewString(enc.data(), enc.size())), true;
      JHeader* res = (JHeader*)jvmNewArray(8, (int32_t)enc.size());
      if (!enc.empty())
        memcpy(res + 1, enc.data(), enc.size());
      return out = JVal::ofRef(res), true;
    }
    return false;
  }
  if (cn == "java/util/Base64$Decoder") {
    JBase64DecFields* df = (JBase64DecFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "decode") {
      std::vector<uint8_t> dec;
      JHeader* arg = (JHeader*)ca[1].p();
      if (!arg)
        jvmThrowNew("java/lang/NullPointerException", "");
      if (isJString(arg))
        dec = base64DecodeBytes((const uint8_t*)jstrData(arg), (size_t)arg->len, df->isUrl != 0);
      else
        dec = base64DecodeBytes((const uint8_t*)(arg + 1), (size_t)arg->len, df->isUrl != 0);
      JHeader* res = (JHeader*)jvmNewArray(8, (int32_t)dec.size());
      if (!dec.empty())
        memcpy(res + 1, dec.data(), dec.size());
      return out = JVal::ofRef(res), true;
    }
    return false;
  }
  if (cn == "java/util/Scanner") {
    JScannerFields* sc = scBody(ca[0].p());
    if (mn == "<init>") {
      JHeader* arg = (JHeader*)ca[1].p();
      if (!arg)
        jvmThrowNew("java/lang/NullPointerException", "");
      if (isJString(arg)) {
        sc->src = arg;
      } else if (arg->cls == rt.clsFile || arg->cls == rt.clsPath) {
        std::string p = arg->cls == rt.clsFile ? fileObjPath(arg) : pathObjStr(arg);
        FILE* fp = fopen(p.c_str(), "rb");
        if (!fp)
          jvmThrowNew("java/io/FileNotFoundException", p);
        std::string data;
        char buf[1024];
        size_t got;
        while ((got = fread(buf, 1, sizeof(buf), fp)) > 0)
          data.append(buf, got);
        fclose(fp);
        sc->src = jvmNewString(data.data(), data.size());
      } else {
        std::string data;
        int32_t ch;
        while ((ch = jvmStreamReadByte(arg)) >= 0)
          data.push_back((char)ch);
        sc->src = jvmNewString(data.data(), data.size());
      }
      sc->delim = nullptr;
      sc->pos = 0;
      return true;
    }
    if (mn == "useDelimiter") {
      JHeader* arg = (JHeader*)ca[1].p();
      if (!arg)
        sc->delim = nullptr;
      else if (arg->cls == rt.clsPattern)
        sc->delim = ((JPatternFields*)(arg + 1))->regex;
      else
        sc->delim = arg;
      return out = ca[0], true;
    }
    if (mn == "hasNext") {
      int32_t a, b, np;
      return out = JVal::ofInt(scNextTokenBounds(sc, a, b, np) ? 1 : 0), true;
    }
    if (mn == "next") {
      int32_t a, b, np;
      if (!scNextTokenBounds(sc, a, b, np))
        jvmThrowNew("java/util/NoSuchElementException", "");
      sc->pos = np;
      return out = JVal::ofRef(jvmNewString(jstrData(sc->src) + a, (size_t)(b - a))), true;
    }
    if (mn == "hasNextInt" || mn == "hasNextLong" || mn == "hasNextDouble") {
      int32_t a, b, np;
      if (!scNextTokenBounds(sc, a, b, np))
        return out = JVal::ofInt(0), true;
      std::string tok(jstrData(sc->src) + a, (size_t)(b - a));
      char* end = nullptr;
      if (mn == "hasNextDouble")
        (void)strtod(tok.c_str(), &end);
      else
        (void)strtoll(tok.c_str(), &end, 10);
      return out = JVal::ofInt(end != tok.c_str() && *end == '\0' ? 1 : 0), true;
    }
    if (mn == "nextInt" || mn == "nextLong" || mn == "nextDouble") {
      int32_t a, b, np;
      if (!scNextTokenBounds(sc, a, b, np))
        jvmThrowNew("java/util/NoSuchElementException", "");
      std::string tok(jstrData(sc->src) + a, (size_t)(b - a));
      sc->pos = np;
      char* end = nullptr;
      if (mn == "nextDouble") {
        double v = strtod(tok.c_str(), &end);
        if (end == tok.c_str() || *end != '\0')
          jvmThrowNew("java/util/InputMismatchException", tok);
        return out = JVal::ofDouble(v), true;
      }
      long long v = strtoll(tok.c_str(), &end, 10);
      if (end == tok.c_str() || *end != '\0')
        jvmThrowNew("java/util/InputMismatchException", tok);
      return out = (mn == "nextLong" ? JVal::ofLong((int64_t)v) : JVal::ofInt((int32_t)v)), true;
    }
    if (mn == "hasNextLine")
      return out = JVal::ofInt(sc->src && sc->pos < sc->src->len ? 1 : 0), true;
    if (mn == "nextLine") {
      if (!sc->src || sc->pos >= sc->src->len)
        jvmThrowNew("java/util/NoSuchElementException", "");
      const char* s = jstrData(sc->src);
      int32_t st = sc->pos, n = sc->src->len;
      while (sc->pos < n && s[sc->pos] != '\n' && s[sc->pos] != '\r')
        sc->pos++;
      int32_t en = sc->pos;
      if (sc->pos < n) {
        if (s[sc->pos] == '\r' && sc->pos + 1 < n && s[sc->pos + 1] == '\n')
          sc->pos += 2;
        else
          sc->pos++;
      }
      return out = JVal::ofRef(jvmNewString(s + st, (size_t)(en - st))), true;
    }
    if (mn == "close")
      return true;
    return false;
  }
  if (cn == "java/util/OptionalInt" || cn == "java/util/OptionalLong" || cn == "java/util/OptionalDouble") {
    if (mn == "of")
      return out = JVal::ofRef(cn == "java/util/OptionalInt"    ? makeOptInt(true, ca[0].i())
                               : cn == "java/util/OptionalLong" ? makeOptLong(true, ca[0].l())
                                                                : makeOptDouble(true, ca[0].d())),
             true;
    if (mn == "empty")
      return out = JVal::ofRef(cn == "java/util/OptionalInt"    ? makeOptInt(false, 0)
                               : cn == "java/util/OptionalLong" ? makeOptLong(false, 0)
                                                                : makeOptDouble(false, 0.0)),
             true;
    if (cn == "java/util/OptionalInt") {
      auto* f = (JOptIntFields*)((JHeader*)ca[0].p() + 1);
      if (mn == "isPresent")
        return out = JVal::ofInt(f->present), true;
      if (mn == "isEmpty")
        return out = JVal::ofInt(!f->present), true;
      if (mn == "getAsInt") {
        if (!f->present)
          jvmThrowNew("java/util/NoSuchElementException", "No value present");
        return out = JVal::ofInt(f->value), true;
      }
      if (mn == "orElse")
        return out = JVal::ofInt(f->present ? f->value : ca[1].i()), true;
      if (mn == "orElseGet")
        return out = JVal::ofInt(f->present ? f->value : (int32_t)callFn0(ca[1].p(), "getAsInt", "()I")), true;
      if (mn == "ifPresent")
        return (void)(f->present && (callFn1(ca[1].p(), "accept", "(I)V", (uint64_t)(int64_t)f->value), true)), true;
    } else if (cn == "java/util/OptionalLong") {
      auto* f = (JOptLongFields*)((JHeader*)ca[0].p() + 1);
      if (mn == "isPresent")
        return out = JVal::ofInt(f->present), true;
      if (mn == "isEmpty")
        return out = JVal::ofInt(!f->present), true;
      if (mn == "getAsLong") {
        if (!f->present)
          jvmThrowNew("java/util/NoSuchElementException", "No value present");
        return out = JVal::ofLong(f->value), true;
      }
      if (mn == "orElse")
        return out = JVal::ofLong(f->present ? f->value : ca[1].l()), true;
      if (mn == "orElseGet")
        return out = JVal::ofLong(f->present ? f->value : (int64_t)callFn0(ca[1].p(), "getAsLong", "()J")), true;
      if (mn == "ifPresent")
        return (void)(f->present && (callFn1(ca[1].p(), "accept", "(J)V", (uint64_t)f->value), true)), true;
    } else {
      auto* f = (JOptDoubleFields*)((JHeader*)ca[0].p() + 1);
      if (mn == "isPresent")
        return out = JVal::ofInt(f->present), true;
      if (mn == "isEmpty")
        return out = JVal::ofInt(!f->present), true;
      if (mn == "getAsDouble") {
        if (!f->present)
          jvmThrowNew("java/util/NoSuchElementException", "No value present");
        return out = JVal::ofDouble(f->value), true;
      }
      if (mn == "orElse")
        return out = JVal::ofDouble(f->present ? f->value : ca[1].d()), true;
      if (mn == "orElseGet")
        return out = JVal::ofDouble(f->present ? f->value : vmBitsToF64(callFn0(ca[1].p(), "getAsDouble", "()D"))), true;
      if (mn == "ifPresent")
        return (void)(f->present && (callFn1(ca[1].p(), "accept", "(D)V", vmF64Bits(f->value)), true)), true;
    }
    return false;
  }
  if (cn == "java/util/IntSummaryStatistics" || cn == "java/util/LongSummaryStatistics" || cn == "java/util/DoubleSummaryStatistics") {
    if (cn == "java/util/IntSummaryStatistics") {
      auto* f = (JIntSummaryFields*)((JHeader*)ca[0].p() + 1);
      if (mn == "<init>")
        return f->count = 0, f->sum = 0, f->min = INT32_MAX, f->max = INT32_MIN, true;
      if (mn == "accept") {
        int32_t v = ca[1].i();
        f->count++;
        f->sum += v;
        f->min = std::min(f->min, v);
        f->max = std::max(f->max, v);
        return true;
      }
      if (mn == "combine") {
        auto* o = (JIntSummaryFields*)((JHeader*)ca[1].p() + 1);
        f->count += o->count;
        f->sum += o->sum;
        f->min = std::min(f->min, o->min);
        f->max = std::max(f->max, o->max);
        return true;
      }
      if (mn == "getCount")
        return out = JVal::ofLong(f->count), true;
      if (mn == "getSum")
        return out = JVal::ofLong(f->sum), true;
      if (mn == "getMin")
        return out = JVal::ofInt(f->min), true;
      if (mn == "getMax")
        return out = JVal::ofInt(f->max), true;
      if (mn == "getAverage")
        return out = JVal::ofDouble(f->count > 0 ? (double)f->sum / (double)f->count : 0.0), true;
    } else if (cn == "java/util/LongSummaryStatistics") {
      auto* f = (JLongSummaryFields*)((JHeader*)ca[0].p() + 1);
      if (mn == "<init>")
        return f->count = 0, f->sum = 0, f->min = INT64_MAX, f->max = INT64_MIN, true;
      if (mn == "accept") {
        int64_t v = ca[1].l();
        f->count++;
        f->sum += v;
        f->min = std::min(f->min, v);
        f->max = std::max(f->max, v);
        return true;
      }
      if (mn == "getCount")
        return out = JVal::ofLong(f->count), true;
      if (mn == "getSum")
        return out = JVal::ofLong(f->sum), true;
      if (mn == "getMin")
        return out = JVal::ofLong(f->min), true;
      if (mn == "getMax")
        return out = JVal::ofLong(f->max), true;
      if (mn == "getAverage")
        return out = JVal::ofDouble(f->count > 0 ? (double)f->sum / (double)f->count : 0.0), true;
    } else {
      auto* f = (JDoubleSummaryFields*)((JHeader*)ca[0].p() + 1);
      if (mn == "<init>")
        return f->count = 0, f->sum = 0.0, f->min = INFINITY, f->max = -INFINITY, true;
      if (mn == "accept") {
        double v = ca[1].d();
        f->count++;
        f->sum += v;
        f->min = jvmMathMinD(f->min, v);
        f->max = jvmMathMaxD(f->max, v);
        return true;
      }
      if (mn == "combine") {
        auto* o = (JDoubleSummaryFields*)((JHeader*)ca[1].p() + 1);
        f->count += o->count;
        f->sum += o->sum;
        f->min = jvmMathMinD(f->min, o->min);
        f->max = jvmMathMaxD(f->max, o->max);
        return true;
      }
      if (mn == "getCount")
        return out = JVal::ofLong(f->count), true;
      if (mn == "getSum")
        return out = JVal::ofDouble(f->sum), true;
      if (mn == "getMin")
        return out = JVal::ofDouble(f->min), true;
      if (mn == "getMax")
        return out = JVal::ofDouble(f->max), true;
      if (mn == "getAverage")
        return out = JVal::ofDouble(f->count > 0 ? f->sum / (double)f->count : 0.0), true;
    }
    return false;
  }
  if (cn == "java/util/stream/Collectors") {
    if (mn == "toList")
      return out = JVal::ofRef(makeCollector(CK_TO_LIST)), true;
    if (mn == "toUnmodifiableList")
      return out = JVal::ofRef(makeCollector(CK_TO_UNMOD_LIST)), true;
    if (mn == "toSet")
      return out = JVal::ofRef(makeCollector(CK_TO_SET)), true;
    if (mn == "toMap")
      return out = JVal::ofRef(makeCollector(CK_TO_MAP, (JHeader*)ca[0].p(), (JHeader*)ca[1].p(), pRaw.size() >= 3 ? (JHeader*)ca[2].p() : nullptr)), true;
    if (mn == "joining")
      return out = JVal::ofRef(makeCollector(CK_JOINING, nullptr, nullptr, nullptr, nullptr,
                                             pRaw.size() >= 1 ? (JHeader*)ca[0].p() : nullptr,
                                             pRaw.size() >= 3 ? (JHeader*)ca[1].p() : nullptr,
                                             pRaw.size() >= 3 ? (JHeader*)ca[2].p() : nullptr)),
             true;
    if (mn == "groupingBy")
      return out = JVal::ofRef(makeCollector(CK_GROUPING_BY, (JHeader*)ca[0].p(), nullptr, nullptr,
                                             pRaw.size() >= 2 ? (JHeader*)ca[1].p() : nullptr)),
             true;
    if (mn == "partitioningBy")
      return out = JVal::ofRef(makeCollector(CK_PARTITIONING_BY, (JHeader*)ca[0].p(), nullptr, nullptr,
                                             pRaw.size() >= 2 ? (JHeader*)ca[1].p() : nullptr)),
             true;
    if (mn == "counting")
      return out = JVal::ofRef(makeCollector(CK_COUNTING)), true;
    if (mn == "summingInt")
      return out = JVal::ofRef(makeCollector(CK_SUMMING_INT, (JHeader*)ca[0].p())), true;
    if (mn == "summingLong")
      return out = JVal::ofRef(makeCollector(CK_SUMMING_LONG, (JHeader*)ca[0].p())), true;
    if (mn == "summingDouble")
      return out = JVal::ofRef(makeCollector(CK_SUMMING_DBL, (JHeader*)ca[0].p())), true;
    if (mn == "averagingInt")
      return out = JVal::ofRef(makeCollector(CK_AVERAGING_INT, (JHeader*)ca[0].p())), true;
    if (mn == "averagingLong")
      return out = JVal::ofRef(makeCollector(CK_AVERAGING_LONG, (JHeader*)ca[0].p())), true;
    if (mn == "averagingDouble")
      return out = JVal::ofRef(makeCollector(CK_AVERAGING_DBL, (JHeader*)ca[0].p())), true;
    if (mn == "summarizingInt")
      return out = JVal::ofRef(makeCollector(CK_SUMMARIZING_INT, (JHeader*)ca[0].p())), true;
    if (mn == "summarizingDouble")
      return out = JVal::ofRef(makeCollector(CK_SUMMARIZING_DBL, (JHeader*)ca[0].p())), true;
    if (mn == "mapping")
      return out = JVal::ofRef(makeCollector(CK_MAPPING, (JHeader*)ca[0].p(), nullptr, nullptr, (JHeader*)ca[1].p())), true;
    return false;
  }
  if (cn == "java/util/stream/Stream" || cn == "java/util/stream/IntStream" ||
      cn == "java/util/stream/LongStream" || cn == "java/util/stream/DoubleStream" ||
      cn == "java/util/stream/BaseStream") {
    int32_t staticEk = cn == "java/util/stream/IntStream"      ? SE_INT
                       : cn == "java/util/stream/LongStream"   ? SE_LONG
                       : cn == "java/util/stream/DoubleStream" ? SE_DBL
                                                               : SE_REF;
    // Static factories
    if (mn == "empty")
      return out = JVal::ofRef(makeStream(SOP_EMPTY, staticEk)), true;
    if (mn == "of") {
      if (pRaw.size() == 1 && pRaw[0] == '[') {
        JHeader* arr = (JHeader*)ca[0].p();
        int32_t op = staticEk == SE_INT ? SOP_ARR_INT : staticEk == SE_LONG ? SOP_ARR_LONG
                                                    : staticEk == SE_DBL    ? SOP_ARR_DBL
                                                                            : SOP_ARR_REF;
        return out = JVal::ofRef(makeStream(op, staticEk, nullptr, arr, nullptr, nullptr, 0, arr ? arr->len : 0)), true;
      }
      if (staticEk == SE_INT) {
        JHeader* arr = (JHeader*)jvmNewArray(10, 1);
        ((int32_t*)(arr + 1))[0] = ca[0].i();
        return out = JVal::ofRef(makeStream(SOP_ARR_INT, SE_INT, nullptr, arr, nullptr, nullptr, 0, 1)), true;
      }
      if (staticEk == SE_LONG) {
        JHeader* arr = (JHeader*)jvmNewArray(11, 1);
        ((int64_t*)(arr + 1))[0] = ca[0].l();
        return out = JVal::ofRef(makeStream(SOP_ARR_LONG, SE_LONG, nullptr, arr, nullptr, nullptr, 0, 1)), true;
      }
      if (staticEk == SE_DBL) {
        JHeader* arr = (JHeader*)jvmNewArray(7, 1);
        ((double*)(arr + 1))[0] = ca[0].d();
        return out = JVal::ofRef(makeStream(SOP_ARR_DBL, SE_DBL, nullptr, arr, nullptr, nullptr, 0, 1)), true;
      }
      JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Object;"), 1);
      ((void**)(arr + 1))[0] = ca[0].p();
      return out = JVal::ofRef(makeStream(SOP_ARR_REF, SE_REF, nullptr, arr, nullptr, nullptr, 0, 1)), true;
    }
    if (mn == "range" || mn == "rangeClosed") {
      bool closed = (mn == "rangeClosed");
      if (staticEk == SE_INT) {
        int64_t a = ca[0].i(), b = (int64_t)ca[1].i() + (closed ? 1 : 0);
        return out = JVal::ofRef(makeStream(SOP_RANGE_INT, SE_INT, nullptr, nullptr, nullptr, nullptr, a, b)), true;
      }
      return out = JVal::ofRef(makeStream(SOP_RANGE_LONG, SE_LONG, nullptr, nullptr, closed ? (JHeader*)jvmBoxBool(1) : nullptr, nullptr, ca[0].l(), ca[1].l())), true;
    }
    if (mn == "concat")
      return out = JVal::ofRef(makeStream(SOP_CONCAT, staticEk, nullptr, (JHeader*)ca[1].p(), (JHeader*)ca[0].p())), true;
    if (mn == "iterate") {
      JHeader* fn1 = (JHeader*)ca[1].p();
      JHeader* fn2 = pRaw.size() >= 3 ? (JHeader*)ca[2].p() : nullptr;
      if (staticEk == SE_REF)
        return out = JVal::ofRef(makeStream(SOP_ITERATE, SE_REF, nullptr, (JHeader*)ca[0].p(), fn1, fn2)), true;
      return out = JVal::ofRef(makeStream(SOP_ITERATE, staticEk, nullptr, nullptr, fn1, fn2, (int64_t)ca[0].u)), true;
    }
    if (mn == "generate")
      return out = JVal::ofRef(makeStream(SOP_GENERATE, staticEk, nullptr, nullptr, (JHeader*)ca[0].p())), true;

    // Instance methods
    JHeader* sh = (JHeader*)ca[0].p();
    if (!sh)
      jvmThrowNew("java/lang/NullPointerException", "");
    int32_t ek = ((JStreamFields*)(sh + 1))->elemKind;
    if (mn == "close" || mn == "sequential" || mn == "parallel" || mn == "unordered")
      return (mn == "close" ? (void)0 : (void)(out = ca[0])), true;
    if (mn == "filter")
      return out = JVal::ofRef(makeStream(SOP_FILTER, ek, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "map")
      return out = JVal::ofRef(makeStream(SOP_MAP, ek, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "flatMap")
      return out = JVal::ofRef(makeStream(SOP_FLATMAP, ek, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "distinct")
      return out = JVal::ofRef(makeStream(SOP_DISTINCT, ek, sh)), true;
    if (mn == "sorted")
      return out = JVal::ofRef(makeStream(SOP_SORTED, ek, sh, nullptr, pRaw.size() == 1 ? (JHeader*)ca[1].p() : nullptr)), true;
    if (mn == "peek")
      return out = JVal::ofRef(makeStream(SOP_PEEK, ek, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "limit") {
      if (ca[1].l() < 0)
        jvmThrowNew("java/lang/IllegalArgumentException", "limit < 0");
      return out = JVal::ofRef(makeStream(SOP_LIMIT, ek, sh, nullptr, nullptr, nullptr, ca[1].l())), true;
    }
    if (mn == "skip") {
      if (ca[1].l() < 0)
        jvmThrowNew("java/lang/IllegalArgumentException", "skip < 0");
      return out = JVal::ofRef(makeStream(SOP_SKIP, ek, sh, nullptr, nullptr, nullptr, ca[1].l())), true;
    }
    if (mn == "mapToInt")
      return out = JVal::ofRef(makeStream(SOP_MAP_TO_INT, SE_INT, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "mapToLong")
      return out = JVal::ofRef(makeStream(SOP_MAP_TO_LONG, SE_LONG, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "mapToDouble")
      return out = JVal::ofRef(makeStream(SOP_MAP_TO_DBL, SE_DBL, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "mapToObj")
      return out = JVal::ofRef(makeStream(SOP_MAP_TO_OBJ, SE_REF, sh, nullptr, (JHeader*)ca[1].p())), true;
    if (mn == "boxed")
      return out = JVal::ofRef(makeStream(SOP_BOXED, SE_REF, sh)), true;
    if (mn == "asLongStream")
      return out = JVal::ofRef(makeStream(SOP_AS_LONG, SE_LONG, sh)), true;
    if (mn == "asDoubleStream")
      return out = JVal::ofRef(makeStream(SOP_AS_DBL, SE_DBL, sh)), true;

    // Terminal operations
    if (mn == "collect") {
      if (pRaw.size() == 1) {
        std::vector<void*> elems;
        evalStreamPipeline(sh, [&](JVal v) { return elems.push_back(v.p()), true; });
        return out = JVal::ofRef(runCollectorOnElems((JCollectorFields*)((JHeader*)ca[1].p() + 1), elems)), true;
      }
      // 3-arg collect(Supplier, BiConsumer/Obj*Consumer, BiConsumer)
      void* acc = (void*)(uintptr_t)callFn0(ca[1].p(), "get", "()Ljava/lang/Object;");
      evalStreamPipeline(sh, [&](JVal v) {
        if (ek == SE_INT)
          callFn2(ca[2].p(), "accept", "(Ljava/lang/Object;I)V", (uint64_t)(uintptr_t)acc, v.u);
        else if (ek == SE_LONG)
          callFn2(ca[2].p(), "accept", "(Ljava/lang/Object;J)V", (uint64_t)(uintptr_t)acc, v.u);
        else if (ek == SE_DBL)
          callFn2(ca[2].p(), "accept", "(Ljava/lang/Object;D)V", (uint64_t)(uintptr_t)acc, v.u);
        else
          callFn2(ca[2].p(), "accept", "(Ljava/lang/Object;Ljava/lang/Object;)V", (uint64_t)(uintptr_t)acc, v.u);
        return true;
      });
      return out = JVal::ofRef(acc), true;
    }
    if (mn == "toList") {
      JHeader* al = jvmNewObjRaw(rt.clsArrayList);
      jvmAlInit(al, 16);
      evalStreamPipeline(sh, [&](JVal v) { return jvmAlAdd(al, v.p()), true; });
      JHeader* ul = jvmNewObjRaw(rt.clsUnmodList);
      memcpy(ul + 1, &al, sizeof(al));
      return out = JVal::ofRef(ul), true;
    }
    if (mn == "forEach" || mn == "forEachOrdered") {
      evalStreamPipeline(sh, [&](JVal v) {
        if (ek == SE_INT)
          callFn1(ca[1].p(), "accept", "(I)V", v.u);
        else if (ek == SE_LONG)
          callFn1(ca[1].p(), "accept", "(J)V", v.u);
        else if (ek == SE_DBL)
          callFn1(ca[1].p(), "accept", "(D)V", v.u);
        else
          callFn1(ca[1].p(), "accept", "(Ljava/lang/Object;)V", v.u);
        return true;
      });
      return true;
    }
    if (mn == "count") {
      int64_t cnt = 0;
      evalStreamPipeline(sh, [&](JVal) { return cnt++, true; });
      return out = JVal::ofLong(cnt), true;
    }
    if (mn == "sum") {
      if (ek == SE_INT) {
        int32_t s = 0;
        evalStreamPipeline(sh, [&](JVal v) { return s += v.i(), true; });
        return out = JVal::ofInt(s), true;
      }
      if (ek == SE_LONG) {
        int64_t s = 0;
        evalStreamPipeline(sh, [&](JVal v) { return s += v.l(), true; });
        return out = JVal::ofLong(s), true;
      }
      double s = 0.0;
      evalStreamPipeline(sh, [&](JVal v) { return s += v.d(), true; });
      return out = JVal::ofDouble(s), true;
    }
    if (mn == "average") {
      int64_t cnt = 0;
      double s = 0.0;
      evalStreamPipeline(sh, [&](JVal v) {
        cnt++;
        s += ek == SE_INT ? (double)v.i() : ek == SE_LONG ? (double)v.l()
                                                          : v.d();
        return true;
      });
      return out = JVal::ofRef(makeOptDouble(cnt > 0, cnt > 0 ? s / (double)cnt : 0.0)), true;
    }
    if (mn == "summaryStatistics") {
      if (ek == SE_INT) {
        JHeader* st = jvmNewObjRaw(rt.clsIntSummaryStats);
        auto* f = (JIntSummaryFields*)(st + 1);
        f->min = INT32_MAX;
        f->max = INT32_MIN;
        evalStreamPipeline(sh, [&](JVal v) {
          f->count++;
          f->sum += v.i();
          f->min = std::min(f->min, v.i());
          f->max = std::max(f->max, v.i());
          return true;
        });
        return out = JVal::ofRef(st), true;
      }
      if (ek == SE_LONG) {
        JHeader* st = jvmNewObjRaw(rt.clsLongSummaryStats);
        auto* f = (JLongSummaryFields*)(st + 1);
        f->min = INT64_MAX;
        f->max = INT64_MIN;
        evalStreamPipeline(sh, [&](JVal v) {
          f->count++;
          f->sum += v.l();
          f->min = std::min(f->min, v.l());
          f->max = std::max(f->max, v.l());
          return true;
        });
        return out = JVal::ofRef(st), true;
      }
      JHeader* st = jvmNewObjRaw(rt.clsDoubleSummaryStats);
      auto* f = (JDoubleSummaryFields*)(st + 1);
      f->min = INFINITY;
      f->max = -INFINITY;
      evalStreamPipeline(sh, [&](JVal v) {
        f->count++;
        f->sum += v.d();
        f->min = jvmMathMinD(f->min, v.d());
        f->max = jvmMathMaxD(f->max, v.d());
        return true;
      });
      return out = JVal::ofRef(st), true;
    }
    if (mn == "reduce") {
      if (pRaw.size() == 1) {
        bool any = false;
        JVal acc;
        evalStreamPipeline(sh, [&](JVal v) {
          if (!any) {
            acc = v;
            any = true;
          } else if (ek == SE_INT)
            acc = JVal::ofInt((int32_t)callFn2(ca[1].p(), "applyAsInt", "(II)I", acc.u, v.u));
          else if (ek == SE_LONG)
            acc = JVal::ofLong((int64_t)callFn2(ca[1].p(), "applyAsLong", "(JJ)J", acc.u, v.u));
          else if (ek == SE_DBL)
            acc = JVal{callFn2(ca[1].p(), "applyAsDouble", "(DD)D", acc.u, v.u), JT_DOUBLE};
          else
            acc = JVal::ofRef((void*)(uintptr_t)callFn2(ca[1].p(), "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;", acc.u, v.u));
          return true;
        });
        if (ek == SE_INT)
          return out = JVal::ofRef(makeOptInt(any, any ? acc.i() : 0)), true;
        if (ek == SE_LONG)
          return out = JVal::ofRef(makeOptLong(any, any ? acc.l() : 0)), true;
        if (ek == SE_DBL)
          return out = JVal::ofRef(makeOptDouble(any, any ? acc.d() : 0.0)), true;
        return out = JVal::ofRef(makeOptRef(any ? acc.p() : nullptr)), true;
      }
      JVal acc = ca[1];
      void* op = ca[2].p();
      evalStreamPipeline(sh, [&](JVal v) {
        if (ek == SE_INT)
          acc = JVal::ofInt((int32_t)callFn2(op, "applyAsInt", "(II)I", acc.u, v.u));
        else if (ek == SE_LONG)
          acc = JVal::ofLong((int64_t)callFn2(op, "applyAsLong", "(JJ)J", acc.u, v.u));
        else if (ek == SE_DBL)
          acc = JVal{callFn2(op, "applyAsDouble", "(DD)D", acc.u, v.u), JT_DOUBLE};
        else
          acc = JVal::ofRef((void*)(uintptr_t)callFn2(op, "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;", acc.u, v.u));
        return true;
      });
      return out = acc, true;
    }
    if (mn == "min" || mn == "max") {
      bool isMax = (mn == "max");
      bool any = false;
      JVal best;
      void* cmp = pRaw.size() == 1 ? ca[1].p() : nullptr;
      evalStreamPipeline(sh, [&](JVal v) {
        if (!any) {
          best = v;
          any = true;
        } else {
          bool better = ek == SE_INT    ? (isMax ? v.i() > best.i() : v.i() < best.i())
                        : ek == SE_LONG ? (isMax ? v.l() > best.l() : v.l() < best.l())
                        : ek == SE_DBL  ? (isMax ? v.d() > best.d() : v.d() < best.d())
                                        : (isMax ? jvmCompareObjects(v.p(), best.p(), cmp) > 0 : jvmCompareObjects(v.p(), best.p(), cmp) < 0);
          if (better)
            best = v;
        }
        return true;
      });
      if (ek == SE_INT)
        return out = JVal::ofRef(makeOptInt(any, any ? best.i() : 0)), true;
      if (ek == SE_LONG)
        return out = JVal::ofRef(makeOptLong(any, any ? best.l() : 0)), true;
      if (ek == SE_DBL)
        return out = JVal::ofRef(makeOptDouble(any, any ? best.d() : 0.0)), true;
      return out = JVal::ofRef(makeOptRef(any ? best.p() : nullptr)), true;
    }
    if (mn == "findFirst" || mn == "findAny") {
      bool any = false;
      JVal first;
      evalStreamPipeline(sh, [&](JVal v) {
        first = v;
        any = true;
        return false;
      });
      if (ek == SE_INT)
        return out = JVal::ofRef(makeOptInt(any, any ? first.i() : 0)), true;
      if (ek == SE_LONG)
        return out = JVal::ofRef(makeOptLong(any, any ? first.l() : 0)), true;
      if (ek == SE_DBL)
        return out = JVal::ofRef(makeOptDouble(any, any ? first.d() : 0.0)), true;
      return out = JVal::ofRef(makeOptRef(any ? first.p() : nullptr)), true;
    }
    if (mn == "anyMatch" || mn == "allMatch" || mn == "noneMatch") {
      bool isAny = (mn == "anyMatch"), isAll = (mn == "allMatch");
      bool res = !isAny;
      evalStreamPipeline(sh, [&](JVal v) {
        bool m = ek == SE_INT    ? callFn1(ca[1].p(), "test", "(I)Z", v.u) != 0
                 : ek == SE_LONG ? callFn1(ca[1].p(), "test", "(J)Z", v.u) != 0
                 : ek == SE_DBL  ? callFn1(ca[1].p(), "test", "(D)Z", v.u) != 0
                                 : callFn1(ca[1].p(), "test", "(Ljava/lang/Object;)Z", v.u) != 0;
        if (isAny && m)
          return res = true, false;
        if (isAll && !m)
          return res = false, false;
        if (!isAny && !isAll && m)
          return res = false, false;
        return true;
      });
      return out = JVal::ofInt(res ? 1 : 0), true;
    }
    if (mn == "toArray") {
      std::vector<JVal> items;
      evalStreamPipeline(sh, [&](JVal v) { return items.push_back(v), true; });
      if (ek == SE_INT) {
        JHeader* a = (JHeader*)jvmNewArray(10, (int32_t)items.size());
        for (size_t i = 0; i < items.size(); i++)
          ((int32_t*)(a + 1))[i] = items[i].i();
        return out = JVal::ofRef(a), true;
      }
      if (ek == SE_LONG) {
        JHeader* a = (JHeader*)jvmNewArray(11, (int32_t)items.size());
        for (size_t i = 0; i < items.size(); i++)
          ((int64_t*)(a + 1))[i] = items[i].l();
        return out = JVal::ofRef(a), true;
      }
      if (ek == SE_DBL) {
        JHeader* a = (JHeader*)jvmNewArray(7, (int32_t)items.size());
        for (size_t i = 0; i < items.size(); i++)
          ((double*)(a + 1))[i] = items[i].d();
        return out = JVal::ofRef(a), true;
      }
      JHeader* a = pRaw.size() == 1
                       ? (JHeader*)(uintptr_t)callFn1(ca[1].p(), "apply", "(I)Ljava/lang/Object;", (uint64_t)(int64_t)(int32_t)items.size())
                       : (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Object;"), (int32_t)items.size());
      for (size_t i = 0; i < items.size(); i++)
        ((void**)(a + 1))[i] = items[i].p();
      return out = JVal::ofRef(a), true;
    }
  }
  (void)md;
  return false;
}

__attribute__((noinline)) static bool tryBuiltinConcurrent(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                                                           const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  if (cn == "java/util/concurrent/atomic/AtomicInteger") {
    int32_t* vp = (int32_t*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>")
      return __atomic_store_n(vp, pRaw.size() == 1 ? ca[1].i() : 0, __ATOMIC_SEQ_CST), true;
    if (mn == "get" || mn == "intValue")
      return out = JVal::ofInt(__atomic_load_n(vp, __ATOMIC_SEQ_CST)), true;
    if (mn == "longValue")
      return out = JVal::ofLong(__atomic_load_n(vp, __ATOMIC_SEQ_CST)), true;
    if (mn == "doubleValue")
      return out = JVal::ofDouble((double)__atomic_load_n(vp, __ATOMIC_SEQ_CST)), true;
    if (mn == "set" || mn == "lazySet")
      return __atomic_store_n(vp, ca[1].i(), __ATOMIC_SEQ_CST), true;
    if (mn == "getAndIncrement")
      return out = JVal::ofInt(__atomic_fetch_add(vp, 1, __ATOMIC_SEQ_CST)), true;
    if (mn == "incrementAndGet")
      return out = JVal::ofInt(__atomic_add_fetch(vp, 1, __ATOMIC_SEQ_CST)), true;
    if (mn == "getAndDecrement")
      return out = JVal::ofInt(__atomic_fetch_sub(vp, 1, __ATOMIC_SEQ_CST)), true;
    if (mn == "decrementAndGet")
      return out = JVal::ofInt(__atomic_sub_fetch(vp, 1, __ATOMIC_SEQ_CST)), true;
    if (mn == "getAndAdd")
      return out = JVal::ofInt(__atomic_fetch_add(vp, ca[1].i(), __ATOMIC_SEQ_CST)), true;
    if (mn == "addAndGet")
      return out = JVal::ofInt(__atomic_add_fetch(vp, ca[1].i(), __ATOMIC_SEQ_CST)), true;
    if (mn == "getAndSet")
      return out = JVal::ofInt(__atomic_exchange_n(vp, ca[1].i(), __ATOMIC_SEQ_CST)), true;
    if (mn == "compareAndSet") {
      int32_t exp = ca[1].i();
      return out = JVal::ofInt(__atomic_compare_exchange_n(vp, &exp, ca[2].i(), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) ? 1 : 0), true;
    }
    if (mn == "updateAndGet" || mn == "getAndUpdate") {
      int32_t prev, next;
      do {
        prev = __atomic_load_n(vp, __ATOMIC_SEQ_CST);
        next = (int32_t)callFn1(ca[1].p(), "applyAsInt", "(I)I", (uint64_t)(int64_t)prev);
      } while (!__atomic_compare_exchange_n(vp, &prev, next, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return out = JVal::ofInt(mn == "updateAndGet" ? next : prev), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/atomic/AtomicLong") {
    int64_t* vp = (int64_t*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>")
      return __atomic_store_n(vp, pRaw.size() == 1 ? ca[1].l() : 0, __ATOMIC_SEQ_CST), true;
    if (mn == "get" || mn == "longValue")
      return out = JVal::ofLong(__atomic_load_n(vp, __ATOMIC_SEQ_CST)), true;
    if (mn == "intValue")
      return out = JVal::ofInt((int32_t)__atomic_load_n(vp, __ATOMIC_SEQ_CST)), true;
    if (mn == "set" || mn == "lazySet")
      return __atomic_store_n(vp, ca[1].l(), __ATOMIC_SEQ_CST), true;
    if (mn == "getAndIncrement")
      return out = JVal::ofLong(__atomic_fetch_add(vp, 1LL, __ATOMIC_SEQ_CST)), true;
    if (mn == "incrementAndGet")
      return out = JVal::ofLong(__atomic_add_fetch(vp, 1LL, __ATOMIC_SEQ_CST)), true;
    if (mn == "getAndDecrement")
      return out = JVal::ofLong(__atomic_fetch_sub(vp, 1LL, __ATOMIC_SEQ_CST)), true;
    if (mn == "decrementAndGet")
      return out = JVal::ofLong(__atomic_sub_fetch(vp, 1LL, __ATOMIC_SEQ_CST)), true;
    if (mn == "getAndAdd")
      return out = JVal::ofLong(__atomic_fetch_add(vp, ca[1].l(), __ATOMIC_SEQ_CST)), true;
    if (mn == "addAndGet")
      return out = JVal::ofLong(__atomic_add_fetch(vp, ca[1].l(), __ATOMIC_SEQ_CST)), true;
    if (mn == "getAndSet")
      return out = JVal::ofLong(__atomic_exchange_n(vp, ca[1].l(), __ATOMIC_SEQ_CST)), true;
    if (mn == "compareAndSet") {
      int64_t exp = ca[1].l();
      return out = JVal::ofInt(__atomic_compare_exchange_n(vp, &exp, ca[2].l(), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) ? 1 : 0), true;
    }
    if (mn == "updateAndGet" || mn == "getAndUpdate") {
      int64_t prev, next;
      do {
        prev = __atomic_load_n(vp, __ATOMIC_SEQ_CST);
        next = (int64_t)callFn1(ca[1].p(), "applyAsLong", "(J)J", (uint64_t)prev);
      } while (!__atomic_compare_exchange_n(vp, &prev, next, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return out = JVal::ofLong(mn == "updateAndGet" ? next : prev), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/atomic/AtomicBoolean") {
    int32_t* vp = (int32_t*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>")
      return __atomic_store_n(vp, pRaw.size() == 1 && ca[1].i() ? 1 : 0, __ATOMIC_SEQ_CST), true;
    if (mn == "get")
      return out = JVal::ofInt(__atomic_load_n(vp, __ATOMIC_SEQ_CST) ? 1 : 0), true;
    if (mn == "set" || mn == "lazySet")
      return __atomic_store_n(vp, ca[1].i() ? 1 : 0, __ATOMIC_SEQ_CST), true;
    if (mn == "getAndSet")
      return out = JVal::ofInt(__atomic_exchange_n(vp, ca[1].i() ? 1 : 0, __ATOMIC_SEQ_CST) ? 1 : 0), true;
    if (mn == "compareAndSet") {
      int32_t exp = ca[1].i() ? 1 : 0;
      return out = JVal::ofInt(__atomic_compare_exchange_n(vp, &exp, ca[2].i() ? 1 : 0, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) ? 1 : 0), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/atomic/AtomicReference") {
    void** vp = (void**)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>")
      return __atomic_store_n(vp, pRaw.size() == 1 ? ca[1].p() : nullptr, __ATOMIC_SEQ_CST), true;
    if (mn == "get")
      return out = JVal::ofRef(__atomic_load_n(vp, __ATOMIC_SEQ_CST)), true;
    if (mn == "set" || mn == "lazySet")
      return __atomic_store_n(vp, ca[1].p(), __ATOMIC_SEQ_CST), true;
    if (mn == "getAndSet")
      return out = JVal::ofRef(__atomic_exchange_n(vp, ca[1].p(), __ATOMIC_SEQ_CST)), true;
    if (mn == "compareAndSet") {
      void* exp = ca[1].p();
      return out = JVal::ofInt(__atomic_compare_exchange_n(vp, &exp, ca[2].p(), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) ? 1 : 0), true;
    }
    if (mn == "updateAndGet" || mn == "getAndUpdate") {
      void *prev, *next;
      do {
        prev = __atomic_load_n(vp, __ATOMIC_SEQ_CST);
        next = (void*)(uintptr_t)callFn1(ca[1].p(), "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)prev);
      } while (!__atomic_compare_exchange_n(vp, &prev, next, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
      return out = JVal::ofRef(mn == "updateAndGet" ? next : prev), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/locks/ReentrantLock" || cn == "java/util/concurrent/locks/Lock") {
    if (mn == "<init>")
      return (void)getLockState(ca[0].p()), true;
    JReentrantLockState* st = getLockState(ca[0].p());
    pthread_t self = pthread_self();
    if (mn == "lock") {
      pthread_mutex_lock(&st->mtx);
      while (st->holdCount > 0 && !pthread_equal(st->owner, self))
        pthread_cond_wait(&st->cv, &st->mtx);
      st->owner = self;
      st->holdCount++;
      pthread_mutex_unlock(&st->mtx);
      return true;
    }
    if (mn == "unlock") {
      pthread_mutex_lock(&st->mtx);
      if (st->holdCount <= 0 || !pthread_equal(st->owner, self)) {
        pthread_mutex_unlock(&st->mtx);
        jvmThrowNew("java/lang/IllegalMonitorStateException", "");
      }
      st->holdCount--;
      if (st->holdCount == 0)
        pthread_cond_signal(&st->cv);
      pthread_mutex_unlock(&st->mtx);
      return true;
    }
    if (mn == "tryLock") {
      pthread_mutex_lock(&st->mtx);
      bool ok = false;
      if (st->holdCount == 0 || pthread_equal(st->owner, self)) {
        st->owner = self;
        st->holdCount++;
        ok = true;
      } else if (pRaw.size() == 2) {
        struct timespec ts = makeAbsDeadlineNanos(timeUnitToNanos(ca[2].p(), ca[1].l()));
        while (st->holdCount > 0 && !pthread_equal(st->owner, self))
          if (pthread_cond_timedwait(&st->cv, &st->mtx, &ts) == ETIMEDOUT)
            break;
        if (st->holdCount == 0 || pthread_equal(st->owner, self)) {
          st->owner = self;
          st->holdCount++;
          ok = true;
        }
      }
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(ok ? 1 : 0), true;
    }
    if (mn == "isHeldByCurrentThread") {
      pthread_mutex_lock(&st->mtx);
      bool h = st->holdCount > 0 && pthread_equal(st->owner, self);
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(h ? 1 : 0), true;
    }
    if (mn == "isLocked") {
      pthread_mutex_lock(&st->mtx);
      bool l = st->holdCount > 0;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(l ? 1 : 0), true;
    }
    if (mn == "getHoldCount") {
      pthread_mutex_lock(&st->mtx);
      int32_t c = pthread_equal(st->owner, self) ? st->holdCount : 0;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(c), true;
    }
    if (mn == "newCondition") {
      JHeader* cond = jvmNewObjRaw(rt.clsCondition);
      auto* cs = new JCondState();
      void* lk = ca[0].p();
      memcpy(cond + 1, &lk, 8);
      int64_t ch = (int64_t)(uintptr_t)cs;
      memcpy((uint8_t*)(cond + 1) + 8, &ch, 8);
      jvmRegisterNative(cond, cs, &deleteNative<JCondState>);
      return out = JVal::ofRef(cond), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/locks/Condition") {
    void* lkObj = nullptr;
    int64_t ch = 0;
    memcpy(&lkObj, (JHeader*)ca[0].p() + 1, 8);
    memcpy(&ch, (uint8_t*)((JHeader*)ca[0].p() + 1) + 8, 8);
    JReentrantLockState* lst = getLockState(lkObj);
    JCondState* cst = (JCondState*)(uintptr_t)ch;
    pthread_t self = pthread_self();
    if (mn == "await") {
      pthread_mutex_lock(&lst->mtx);
      if (lst->holdCount <= 0 || !pthread_equal(lst->owner, self)) {
        pthread_mutex_unlock(&lst->mtx);
        jvmThrowNew("java/lang/IllegalMonitorStateException", "");
      }
      int32_t saved = lst->holdCount;
      lst->holdCount = 0;
      pthread_cond_signal(&lst->cv);
      bool timedOut = false;
      if (pRaw.empty()) {
        pthread_cond_wait(&cst->cv, &lst->mtx);
      } else {
        struct timespec ts = makeAbsDeadlineNanos(timeUnitToNanos(ca[2].p(), ca[1].l()));
        timedOut = (pthread_cond_timedwait(&cst->cv, &lst->mtx, &ts) == ETIMEDOUT);
      }
      while (lst->holdCount > 0 && !pthread_equal(lst->owner, self))
        pthread_cond_wait(&lst->cv, &lst->mtx);
      lst->owner = self;
      lst->holdCount = saved;
      pthread_mutex_unlock(&lst->mtx);
      if (!pRaw.empty())
        out = JVal::ofInt(timedOut ? 0 : 1);
      return true;
    }
    if (mn == "signal" || mn == "signalAll") {
      pthread_mutex_lock(&lst->mtx);
      if (lst->holdCount <= 0 || !pthread_equal(lst->owner, self)) {
        pthread_mutex_unlock(&lst->mtx);
        jvmThrowNew("java/lang/IllegalMonitorStateException", "");
      }
      if (mn == "signalAll")
        pthread_cond_broadcast(&cst->cv);
      else
        pthread_cond_signal(&cst->cv);
      pthread_mutex_unlock(&lst->mtx);
      return true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/CountDownLatch") {
    int64_t* sp = (int64_t*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>") {
      if (ca[1].i() < 0)
        jvmThrowNew("java/lang/IllegalArgumentException", "count < 0");
      auto* st = new JLatchState(ca[1].i());
      *sp = (int64_t)(uintptr_t)st;
      jvmRegisterNative((JHeader*)ca[0].p(), st, &deleteNative<JLatchState>);
      return true;
    }
    JLatchState* st = (JLatchState*)(uintptr_t)*sp;
    if (mn == "countDown") {
      pthread_mutex_lock(&st->mtx);
      if (st->count > 0 && --st->count == 0)
        pthread_cond_broadcast(&st->cv);
      pthread_mutex_unlock(&st->mtx);
      return true;
    }
    if (mn == "await") {
      pthread_mutex_lock(&st->mtx);
      bool ok = true;
      if (pRaw.empty()) {
        while (st->count > 0)
          pthread_cond_wait(&st->cv, &st->mtx);
      } else {
        struct timespec ts = makeAbsDeadlineNanos(timeUnitToNanos(ca[2].p(), ca[1].l()));
        while (st->count > 0) {
          if (pthread_cond_timedwait(&st->cv, &st->mtx, &ts) == ETIMEDOUT) {
            ok = false;
            break;
          }
        }
      }
      pthread_mutex_unlock(&st->mtx);
      if (!pRaw.empty())
        out = JVal::ofInt(ok ? 1 : 0);
      return true;
    }
    if (mn == "getCount") {
      pthread_mutex_lock(&st->mtx);
      int64_t c = st->count;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofLong(c), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/Semaphore") {
    int64_t* sp = (int64_t*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>") {
      auto* st = new JSemState(ca[1].i());
      *sp = (int64_t)(uintptr_t)st;
      jvmRegisterNative((JHeader*)ca[0].p(), st, &deleteNative<JSemState>);
      return true;
    }
    JSemState* st = (JSemState*)(uintptr_t)*sp;
    if (mn == "acquire") {
      int32_t n = pRaw.size() == 1 ? ca[1].i() : 1;
      pthread_mutex_lock(&st->mtx);
      while (st->permits < n)
        pthread_cond_wait(&st->cv, &st->mtx);
      st->permits -= n;
      pthread_mutex_unlock(&st->mtx);
      return true;
    }
    if (mn == "release") {
      int32_t n = pRaw.size() == 1 ? ca[1].i() : 1;
      pthread_mutex_lock(&st->mtx);
      st->permits += n;
      pthread_cond_broadcast(&st->cv);
      pthread_mutex_unlock(&st->mtx);
      return true;
    }
    if (mn == "tryAcquire") {
      int32_t n = (pRaw.size() == 1 && pRaw[0] == 'I') ? ca[1].i() : 1;
      pthread_mutex_lock(&st->mtx);
      bool ok = false;
      if (st->permits >= n) {
        st->permits -= n;
        ok = true;
      }
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(ok ? 1 : 0), true;
    }
    if (mn == "availablePermits") {
      pthread_mutex_lock(&st->mtx);
      int32_t p = st->permits;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(p), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/TimeUnit") {
    if (mn == "toNanos")
      return out = JVal::ofLong(timeUnitToNanos(ca[0].p(), ca[1].l())), true;
    if (mn == "toMillis")
      return out = JVal::ofLong(timeUnitToNanos(ca[0].p(), ca[1].l()) / 1000000LL), true;
    if (mn == "toSeconds")
      return out = JVal::ofLong(timeUnitToNanos(ca[0].p(), ca[1].l()) / 1000000000LL), true;
    if (mn == "sleep")
      return jvmThreadSleep(timeUnitToNanos(ca[0].p(), ca[1].l()) / 1000000LL), true;
    return false;
  }
  if (cn == "java/util/concurrent/ConcurrentHashMap" || cn == "java/util/concurrent/ConcurrentMap") {
    if (mn == "<init>")
      return jvmChmInit(ca[0].p(), pRaw.size() >= 1 && pRaw[0] == 'I' ? ca[1].i() : 16), true;
    if (mn == "put")
      return out = JVal::ofRef(jvmChmPut(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "get")
      return out = JVal::ofRef(jvmChmGet(ca[0].p(), ca[1].p())), true;
    if (mn == "getOrDefault")
      return out = JVal::ofRef(jvmChmGetOrDefault(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "remove")
      return out = JVal::ofRef(jvmChmRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "putIfAbsent")
      return out = JVal::ofRef(jvmChmPutIfAbsent(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "computeIfAbsent")
      return out = JVal::ofRef(jvmChmComputeIfAbsent(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmChmSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmChmSize(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "clear")
      return jvmChmClear(ca[0].p()), true;
    if (mn == "containsKey")
      return out = JVal::ofInt(jvmChmContainsKey(ca[0].p(), ca[1].p())), true;
    if (mn == "keySet")
      return out = JVal::ofRef(jvmChmKeySet(ca[0].p())), true;
    if (mn == "values")
      return out = JVal::ofRef(jvmChmValues(ca[0].p())), true;
    if (mn == "forEach")
      return jvmChmForEach(ca[0].p(), ca[1].p()), true;
    return false;
  }
  if (cn == "java/util/concurrent/ArrayBlockingQueue" || cn == "java/util/concurrent/LinkedBlockingQueue" ||
      cn == "java/util/concurrent/BlockingQueue") {
    if (mn == "<init>")
      return jvmBqInit(ca[0].p(), pRaw.size() >= 1 && pRaw[0] == 'I' ? ca[1].i() : INT32_MAX), true;
    if (mn == "put")
      return jvmBqPut(ca[0].p(), ca[1].p()), true;
    if (mn == "take")
      return out = JVal::ofRef(jvmBqTake(ca[0].p())), true;
    if (mn == "offer")
      return out = JVal::ofInt(pRaw.size() == 3 ? jvmBqOfferTimed(ca[0].p(), ca[1].p(), ca[2].l(), ca[3].p())
                                                : jvmBqOffer(ca[0].p(), ca[1].p())),
             true;
    if (mn == "poll")
      return out = JVal::ofRef(pRaw.size() == 2 ? jvmBqPollTimed(ca[0].p(), ca[1].l(), ca[2].p())
                                                : jvmBqPoll(ca[0].p())),
             true;
    if (mn == "peek") {
      JBlockQueueFields* bf = nullptr;
      JBlockQueueState* st = bqState(ca[0].p(), bf);
      pthread_mutex_lock(&st->mtx);
      void* r = bf->size > 0 ? ((void**)(bf->data + 1))[bf->head] : nullptr;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofRef(r), true;
    }
    if (mn == "size")
      return out = JVal::ofInt(jvmBqSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmBqSize(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "remainingCapacity") {
      JBlockQueueFields* bf = nullptr;
      JBlockQueueState* st = bqState(ca[0].p(), bf);
      pthread_mutex_lock(&st->mtx);
      int32_t rem = bf->cap - bf->size;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(rem), true;
    }
    if (mn == "clear")
      return jvmBqClear(ca[0].p()), true;
    if (mn == "contains")
      return out = JVal::ofInt(jvmBqContains(ca[0].p(), ca[1].p())), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmBqIterator(ca[0].p())), true;
    return false;
  }
  if (cn == "java/util/concurrent/Executors") {
    if (mn == "newFixedThreadPool" || mn == "newSingleThreadExecutor" || mn == "newCachedThreadPool") {
      int32_t nt = mn == "newFixedThreadPool" ? ca[0].i() : (mn == "newSingleThreadExecutor" ? 1 : 4);
      JHeader* exObj = jvmNewObjRaw(rt.clsThreadPoolExec);
      JExecutorState* st = createExecutorState(nt);
      int64_t h = (int64_t)(uintptr_t)st;
      memcpy(exObj + 1, &h, 8);
      return out = JVal::ofRef(exObj), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/ThreadPoolExecutor" || cn == "java/util/concurrent/ExecutorService" ||
      cn == "java/util/concurrent/Executor") {
    int64_t eh = 0;
    memcpy(&eh, (JHeader*)ca[0].p() + 1, 8);
    JExecutorState* ex = (JExecutorState*)(uintptr_t)eh;
    if (mn == "execute") {
      JHeader* r = (JHeader*)ca[1].p();
      if (!r)
        jvmThrowNew("java/lang/NullPointerException", "");
      executorEnqueue(ex, [r]() {
        ExcFrame ef;
        ef.prev = nullptr;
        ef.savedInterp = nullptr;
        ef.savedSyncDepth = 0;
        gExcTop = &ef;
        if (setjmp(ef.jb) != 0) {
          gExcTop = nullptr;
          gPendingExc = nullptr;
          return;
        }
        callFn0(r, "run", "()V");
        gExcTop = nullptr;
      });
      return true;
    }
    if (mn == "submit") {
      JHeader* task = (JHeader*)ca[1].p();
      if (!task)
        jvmThrowNew("java/lang/NullPointerException", "");
      JHeader* fut = jvmMakeFuture(false, nullptr);
      bool isCall = md.find("Callable") != std::string::npos;
      JHeader* fixedRes = pRaw.size() == 2 ? (JHeader*)ca[2].p() : nullptr;
      executorEnqueue(ex, [task, fut, isCall, fixedRes]() {
        runTaskIntoFuture(fut, [&]() -> void* {
          if (isCall)
            return (void*)(uintptr_t)callFn0(task, "call", "()Ljava/lang/Object;");
          callFn0(task, "run", "()V");
          return fixedRes;
        });
      });
      return out = JVal::ofRef(fut), true;
    }
    if (mn == "shutdown" || mn == "shutdownNow") {
      executorShutdownAndJoin(ex, 0, false);
      if (mn == "shutdownNow") {
        JHeader* al = jvmNewObjRaw(rt.clsArrayList);
        jvmAlInit(al, 0);
        out = JVal::ofRef(al);
      }
      return true;
    }
    if (mn == "isShutdown") {
      pthread_mutex_lock(&ex->mtx);
      bool s = ex->shutdown;
      pthread_mutex_unlock(&ex->mtx);
      return out = JVal::ofInt(s ? 1 : 0), true;
    }
    if (mn == "isTerminated") {
      pthread_mutex_lock(&ex->mtx);
      bool t = ex->shutdown && ex->aliveWorkers == 0;
      pthread_mutex_unlock(&ex->mtx);
      return out = JVal::ofInt(t ? 1 : 0), true;
    }
    if (mn == "awaitTermination") {
      int64_t ns = timeUnitToNanos(ca[2].p(), ca[1].l());
      return out = JVal::ofInt(executorShutdownAndJoin(ex, ns, true) ? 1 : 0), true;
    }
    return false;
  }
  if (cn == "java/util/concurrent/CompletableFuture" || cn == "java/util/concurrent/Future" ||
      cn == "java/util/concurrent/CompletionStage") {
    if (mn == "<init>")
      return (void)futureState(ca[0].p()), true;
    if (mn == "completedFuture")
      return out = JVal::ofRef(jvmMakeFuture(true, ca[0].p())), true;
    if (mn == "supplyAsync" || mn == "runAsync") {
      bool isSupply = (mn == "supplyAsync");
      JHeader* fn = (JHeader*)ca[0].p();
      JHeader* fut = jvmMakeFuture(false, nullptr);
      JExecutorState* pool = nullptr;
      if (pRaw.size() >= 2 && ca[1].p()) {
        int64_t eh = 0;
        memcpy(&eh, (JHeader*)ca[1].p() + 1, 8);
        pool = (JExecutorState*)(uintptr_t)eh;
      }
      if (!pool)
        pool = getCommonPool();
      executorEnqueue(pool, [fn, fut, isSupply]() {
        runTaskIntoFuture(fut, [&]() -> void* {
          if (isSupply)
            return (void*)(uintptr_t)callFn0(fn, "get", "()Ljava/lang/Object;");
          callFn0(fn, "run", "()V");
          return nullptr;
        });
      });
      return out = JVal::ofRef(fut), true;
    }
    if (mn == "allOf") {
      JHeader* arr = (JHeader*)ca[0].p();
      JHeader* fut = jvmMakeFuture(false, nullptr);
      std::vector<JHeader*> futs;
      if (arr) {
        JHeader** el = (JHeader**)(arr + 1);
        for (int32_t i = 0; i < arr->len; i++)
          if (el[i])
            futs.push_back(el[i]);
      }
      bool allDone = true;
      for (JHeader* f : futs) {
        JFutureState* st = futureState(f);
        pthread_mutex_lock(&st->mtx);
        if (!st->done)
          allDone = false;
        pthread_mutex_unlock(&st->mtx);
      }
      if (allDone)
        runTaskIntoFuture(fut, [&]() -> void* {
          for (JHeader* f : futs)
            jvmFutureGet(f, true);
          return nullptr;
        });
      else
        executorEnqueue(getCommonPool(), [futs, fut]() {
          runTaskIntoFuture(fut, [&]() -> void* {
            for (JHeader* f : futs)
              jvmFutureGet(f, true);
            return nullptr;
          });
        });
      return out = JVal::ofRef(fut), true;
    }
    if (mn == "get")
      return out = JVal::ofRef(jvmFutureGet(ca[0].p(), false)), true;
    if (mn == "join")
      return out = JVal::ofRef(jvmFutureGet(ca[0].p(), true)), true;
    if (mn == "isDone") {
      JFutureState* st = futureState(ca[0].p());
      pthread_mutex_lock(&st->mtx);
      bool d = st->done;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(d ? 1 : 0), true;
    }
    if (mn == "isCancelled") {
      JFutureState* st = futureState(ca[0].p());
      pthread_mutex_lock(&st->mtx);
      bool c = st->cancelled;
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(c ? 1 : 0), true;
    }
    if (mn == "cancel") {
      JFutureState* st = futureState(ca[0].p());
      pthread_mutex_lock(&st->mtx);
      bool ok = !st->done;
      if (ok) {
        st->cancelled = true;
        st->done = true;
        pthread_cond_broadcast(&st->cv);
      }
      pthread_mutex_unlock(&st->mtx);
      return out = JVal::ofInt(ok ? 1 : 0), true;
    }
    if (mn == "complete")
      return out = JVal::ofInt(jvmFutureComplete(ca[0].p(), ca[1].p(), nullptr) ? 1 : 0), true;
    if (mn == "completeExceptionally")
      return out = JVal::ofInt(jvmFutureComplete(ca[0].p(), nullptr, ca[1].p()) ? 1 : 0), true;
    if (mn == "thenApply" || mn == "thenCompose" || mn == "thenAccept" || mn == "thenRun" || mn == "exceptionally") {
      JHeader* src = (JHeader*)ca[0].p();
      JHeader* fn = (JHeader*)ca[1].p();
      JHeader* dst = jvmMakeFuture(false, nullptr);
      auto work = [src, fn, dst, mn]() {
        if (mn == "exceptionally") {
          JFutureState* st = futureState(src);
          JFutureFields* ff = (JFutureFields*)(src + 1);
          pthread_mutex_lock(&st->mtx);
          while (!st->done)
            pthread_cond_wait(&st->cv, &st->mtx);
          bool he = st->hasExc;
          void *r = ff->result, *ex = ff->exception;
          pthread_mutex_unlock(&st->mtx);
          if (!he) {
            jvmFutureComplete(dst, r, nullptr);
            return;
          }
          runTaskIntoFuture(dst, [&]() -> void* {
            return (void*)(uintptr_t)callFn1(fn, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)ex);
          });
          return;
        }
        runTaskIntoFuture(dst, [&]() -> void* {
          void* r = jvmFutureGet(src, true);
          if (mn == "thenApply")
            return (void*)(uintptr_t)callFn1(fn, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)r);
          if (mn == "thenCompose") {
            void* nextF = (void*)(uintptr_t)callFn1(fn, "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", (uint64_t)(uintptr_t)r);
            return jvmFutureGet(nextF, true);
          }
          if (mn == "thenAccept") {
            callFn1(fn, "accept", "(Ljava/lang/Object;)V", (uint64_t)(uintptr_t)r);
            return nullptr;
          }
          callFn0(fn, "run", "()V");
          return nullptr;
        });
      };
      JFutureState* st = futureState(src);
      pthread_mutex_lock(&st->mtx);
      bool ready = st->done;
      pthread_mutex_unlock(&st->mtx);
      if (ready)
        work();
      else
        executorEnqueue(getCommonPool(), std::move(work));
      return out = JVal::ofRef(dst), true;
    }
    if (mn == "thenCombine") {
      JHeader* s1 = (JHeader*)ca[0].p();
      JHeader* s2 = (JHeader*)ca[1].p();
      JHeader* fn = (JHeader*)ca[2].p();
      JHeader* dst = jvmMakeFuture(false, nullptr);
      auto work = [s1, s2, fn, dst]() {
        runTaskIntoFuture(dst, [&]() -> void* {
          void* r1 = jvmFutureGet(s1, true);
          void* r2 = jvmFutureGet(s2, true);
          return (void*)(uintptr_t)callFn2(fn, "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;",
                                           (uint64_t)(uintptr_t)r1, (uint64_t)(uintptr_t)r2);
        });
      };
      JFutureState *st1 = futureState(s1), *st2 = futureState(s2);
      pthread_mutex_lock(&st1->mtx);
      bool d1 = st1->done;
      pthread_mutex_unlock(&st1->mtx);
      pthread_mutex_lock(&st2->mtx);
      bool d2 = st2->done;
      pthread_mutex_unlock(&st2->mtx);
      if (d1 && d2)
        work();
      else
        executorEnqueue(getCommonPool(), std::move(work));
      return out = JVal::ofRef(dst), true;
    }
  }
  (void)md;
  return false;
}

__attribute__((noinline)) static bool tryBuiltinNioAndTime(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                                                           const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  if (cn == "java/nio/charset/Charset") {
    if (mn == "forName") {
      JHeader* cs = jvmNewObjRaw(rt.clsCharset);
      void* s = ca[0].p();
      memcpy(cs + 1, &s, 8);
      return out = JVal::ofRef(cs), true;
    }
    if (mn == "defaultCharset")
      return out = JVal::ofRef((void*)(uintptr_t)rt.clsStandardCharsets->statics[0]), true;
    if (mn == "name" || mn == "displayName") {
      void* s = nullptr;
      memcpy(&s, (JHeader*)ca[0].p() + 1, 8);
      return out = JVal::ofRef(s), true;
    }
    return false;
  }
  if (cn == "java/nio/file/Paths" || cn == "java/nio/file/Path") {
    if ((cn == "java/nio/file/Paths" && mn == "get") || (cn == "java/nio/file/Path" && mn == "of")) {
      std::string p = jstrToStd(ca[0].p());
      if (pRaw.size() >= 2 && ca[1].p()) {
        JHeader* arr = (JHeader*)ca[1].p();
        JHeader** el = (JHeader**)(arr + 1);
        for (int32_t i = 0; i < arr->len; i++)
          if (el[i])
            p = joinPathStr(p, jstrToStd(el[i]));
      }
      return out = JVal::ofRef(makePathObj(p)), true;
    }
    std::string p = pathObjStr(ca[0].p());
    if (mn == "resolve") {
      JHeader* arg = (JHeader*)ca[1].p();
      std::string other = arg->cls == rt.clsPath ? pathObjStr(arg) : jstrToStd(arg);
      return out = JVal::ofRef(makePathObj(joinPathStr(p, other))), true;
    }
    if (mn == "getParent") {
      while (p.size() > 1 && p.back() == '/')
        p.pop_back();
      size_t sl = p.find_last_of('/');
      if (sl == std::string::npos)
        return out = JVal::ofRef(nullptr), true;
      if (sl == 0)
        return out = JVal::ofRef(p == "/" ? nullptr : makePathObj("/")), true;
      return out = JVal::ofRef(makePathObj(p.substr(0, sl))), true;
    }
    if (mn == "getFileName") {
      while (p.size() > 1 && p.back() == '/')
        p.pop_back();
      if (p.empty() || p == "/")
        return out = JVal::ofRef(nullptr), true;
      size_t sl = p.find_last_of('/');
      return out = JVal::ofRef(makePathObj(sl == std::string::npos ? p : p.substr(sl + 1))), true;
    }
    if (mn == "toAbsolutePath") {
      if (!p.empty() && p[0] == '/')
        return out = ca[0], true;
      char cwd[4096];
      std::string base = getcwd(cwd, sizeof(cwd)) ? cwd : "";
      return out = JVal::ofRef(makePathObj(joinPathStr(base, p))), true;
    }
    if (mn == "normalize")
      return out = JVal::ofRef(makePathObj(normalizePathStr(p))), true;
    if (mn == "toFile") {
      JHeader* f = jvmNewObjRaw(rt.clsFile);
      JHeader* ps = jvmNewString(p.data(), p.size());
      memcpy(f + 1, &ps, 8);
      return out = JVal::ofRef(f), true;
    }
    if (mn == "toString")
      return out = JVal::ofRef(jvmNewString(p.data(), p.size())), true;
    return false;
  }
  if (cn == "java/nio/file/Files") {
    std::string p = pathObjStr(ca[0].p());
    if (mn == "readString" || mn == "readAllBytes" || mn == "readAllLines" || mn == "lines") {
      FILE* fp = fopen(p.c_str(), "rb");
      if (!fp)
        jvmThrowNew("java/nio/file/NoSuchFileException", p);
      std::string data;
      char buf[4096];
      size_t got;
      while ((got = fread(buf, 1, sizeof(buf), fp)) > 0)
        data.append(buf, got);
      fclose(fp);
      if (mn == "readString")
        return out = JVal::ofRef(jvmNewString(data.data(), data.size())), true;
      if (mn == "readAllBytes") {
        JHeader* arr = (JHeader*)jvmNewArray(8, (int32_t)data.size());
        if (!data.empty())
          memcpy(arr + 1, data.data(), data.size());
        return out = JVal::ofRef(arr), true;
      }
      JHeader* al = jvmNewObjRaw(rt.clsArrayList);
      jvmAlInit(al, 16);
      size_t i = 0;
      while (i < data.size()) {
        size_t st = i;
        while (i < data.size() && data[i] != '\n' && data[i] != '\r')
          i++;
        jvmAlAdd(al, jvmNewString(data.data() + st, i - st));
        if (i < data.size()) {
          if (data[i] == '\r' && i + 1 < data.size() && data[i + 1] == '\n')
            i += 2;
          else
            i++;
        }
      }
      if (mn == "lines")
        return out = JVal::ofRef(jvmStreamFromRefArray(jvmCollectionToRefArray(al))), true;
      return out = JVal::ofRef(al), true;
    }
    if (mn == "writeString") {
      std::string s = objectToStdString(ca[1].p());
      FILE* fp = fopen(p.c_str(), "wb");
      if (!fp)
        jvmThrowNew("java/io/IOException", "Cannot write " + p);
      if (!s.empty())
        fwrite(s.data(), 1, s.size(), fp);
      fclose(fp);
      return out = ca[0], true;
    }
    if (mn == "write") {
      FILE* fp = fopen(p.c_str(), "wb");
      if (!fp)
        jvmThrowNew("java/io/IOException", "Cannot write " + p);
      JHeader* arg = (JHeader*)ca[1].p();
      if (arg && heapKind(arg) == 8) {
        if (arg->len > 0)
          fwrite(arg + 1, 1, (size_t)arg->len, fp);
      } else if (arg) {
        void* itr = jvmListIterator(arg);
        while (jvmItrHasNext(itr)) {
          std::string line = objectToStdString(jvmItrNext(itr)) + "\n";
          fwrite(line.data(), 1, line.size(), fp);
        }
      }
      fclose(fp);
      return out = ca[0], true;
    }
    if (mn == "exists") {
      struct stat st;
      return out = JVal::ofInt(stat(p.c_str(), &st) == 0 ? 1 : 0), true;
    }
    if (mn == "isDirectory") {
      struct stat st;
      return out = JVal::ofInt(stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode) ? 1 : 0), true;
    }
    if (mn == "isRegularFile") {
      struct stat st;
      return out = JVal::ofInt(stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) ? 1 : 0), true;
    }
    if (mn == "createDirectory") {
      if (mkdir(p.c_str(), 0755) != 0)
        jvmThrowNew(errno == EEXIST ? "java/nio/file/FileAlreadyExistsException" : "java/io/IOException", p);
      return out = ca[0], true;
    }
    if (mn == "createDirectories")
      return mkdirsRecursive(p), out = ca[0], true;
    if (mn == "delete") {
      if (unlink(p.c_str()) != 0 && rmdir(p.c_str()) != 0)
        jvmThrowNew(errno == ENOENT ? "java/nio/file/NoSuchFileException" : "java/io/IOException", p);
      return true;
    }
    if (mn == "deleteIfExists")
      return out = JVal::ofInt(unlink(p.c_str()) == 0 || rmdir(p.c_str()) == 0 ? 1 : 0), true;
    if (mn == "copy") {
      std::string dst = pathObjStr(ca[1].p());
      FILE* in = fopen(p.c_str(), "rb");
      if (!in)
        jvmThrowNew("java/nio/file/NoSuchFileException", p);
      FILE* fo = fopen(dst.c_str(), "wb");
      if (!fo) {
        fclose(in);
        jvmThrowNew("java/io/IOException", dst);
      }
      char buf[4096];
      size_t got;
      while ((got = fread(buf, 1, sizeof(buf), in)) > 0)
        fwrite(buf, 1, got, fo);
      fclose(in);
      fclose(fo);
      return out = ca[1], true;
    }
    if (mn == "move") {
      std::string dst = pathObjStr(ca[1].p());
      if (rename(p.c_str(), dst.c_str()) != 0)
        jvmThrowNew("java/io/IOException", "move failed: " + p);
      return out = ca[1], true;
    }
    if (mn == "size") {
      struct stat st;
      if (stat(p.c_str(), &st) != 0)
        jvmThrowNew("java/nio/file/NoSuchFileException", p);
      return out = JVal::ofLong((int64_t)st.st_size), true;
    }
    if (mn == "list") {
      DIR* d = opendir(p.c_str());
      if (!d)
        jvmThrowNew("java/io/IOException", p);
      std::vector<JHeader*> entries;
      while (struct dirent* ent = readdir(d)) {
        std::string nm = ent->d_name;
        if (nm == "." || nm == "..")
          continue;
        entries.push_back(makePathObj(joinPathStr(p, nm)));
      }
      closedir(d);
      JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/nio/file/Path;"), (int32_t)entries.size());
      JHeader** el = (JHeader**)(arr + 1);
      for (size_t i = 0; i < entries.size(); i++)
        el[i] = entries[i];
      return out = JVal::ofRef(jvmStreamFromRefArray(arr)), true;
    }
    return false;
  }
  if (cn == "java/nio/ByteOrder") {
    if (mn == "nativeOrder") {
      uint16_t x = 1;
      bool le = *(uint8_t*)&x == 1;
      return out = JVal::ofRef((void*)(uintptr_t)rt.clsByteOrder->statics[le ? 1 : 0]), true;
    }
    return false;
  }
  if (cn == "java/nio/ByteBuffer") {
    if (mn == "allocate" || mn == "allocateDirect") {
      int32_t cap = ca[0].i();
      if (cap < 0)
        jvmThrowNew("java/lang/IllegalArgumentException", "negative capacity");
      JHeader* bb = jvmNewObjRaw(rt.clsByteBuffer);
      auto* b = (JByteBufFields*)(bb + 1);
      b->hb = (JHeader*)jvmNewArray(8, cap);
      b->pos = 0;
      b->lim = cap;
      b->cap = cap;
      b->mark = -1;
      b->bigEndian = 1;
      return out = JVal::ofRef(bb), true;
    }
    if (mn == "wrap") {
      JHeader* arr = (JHeader*)ca[0].p();
      if (!arr)
        jvmThrowNew("java/lang/NullPointerException", "");
      int32_t off = pRaw.size() == 3 ? ca[1].i() : 0;
      int32_t len = pRaw.size() == 3 ? ca[2].i() : arr->len;
      if (off < 0 || len < 0 || off + len > arr->len)
        jvmThrowNew("java/lang/IndexOutOfBoundsException", "wrap");
      JHeader* bb = jvmNewObjRaw(rt.clsByteBuffer);
      auto* b = (JByteBufFields*)(bb + 1);
      b->hb = arr;
      b->pos = off;
      b->lim = off + len;
      b->cap = arr->len;
      b->mark = -1;
      b->bigEndian = 1;
      return out = JVal::ofRef(bb), true;
    }
    JByteBufFields* b = bbBody(ca[0].p());
    uint8_t* data = (uint8_t*)(b->hb + 1);
    if (mn == "order") {
      if (pRaw.empty())
        return out = JVal::ofRef((void*)(uintptr_t)rt.clsByteOrder->statics[b->bigEndian ? 0 : 1]), true;
      b->bigEndian = *((uint8_t*)((JHeader*)ca[1].p() + 1) + 8);
      return out = ca[0], true;
    }
    if (mn == "position") {
      if (pRaw.empty())
        return out = JVal::ofInt(b->pos), true;
      int32_t np = ca[1].i();
      if (np < 0 || np > b->lim)
        jvmThrowNew("java/lang/IllegalArgumentException", "position");
      b->pos = np;
      return out = ca[0], true;
    }
    if (mn == "limit") {
      if (pRaw.empty())
        return out = JVal::ofInt(b->lim), true;
      int32_t nl = ca[1].i();
      if (nl < 0 || nl > b->cap)
        jvmThrowNew("java/lang/IllegalArgumentException", "limit");
      b->lim = nl;
      if (b->pos > nl)
        b->pos = nl;
      return out = ca[0], true;
    }
    if (mn == "capacity")
      return out = JVal::ofInt(b->cap), true;
    if (mn == "remaining")
      return out = JVal::ofInt(std::max(0, b->lim - b->pos)), true;
    if (mn == "hasRemaining")
      return out = JVal::ofInt(b->pos < b->lim ? 1 : 0), true;
    if (mn == "flip")
      return b->lim = b->pos, b->pos = 0, b->mark = -1, out = ca[0], true;
    if (mn == "rewind")
      return b->pos = 0, b->mark = -1, out = ca[0], true;
    if (mn == "clear")
      return b->pos = 0, b->lim = b->cap, b->mark = -1, out = ca[0], true;
    if (mn == "array")
      return out = JVal::ofRef(b->hb), true;
    if (mn == "arrayOffset")
      return out = JVal::ofInt(0), true;
    if (mn == "get") {
      if (pRaw.empty()) {
        bbCheckRead(b, b->pos, 1, false);
        return out = JVal::ofInt((int8_t)data[b->pos++]), true;
      }
      if (pRaw.size() == 1 && pRaw[0] == 'I') {
        bbCheckRead(b, ca[1].i(), 1, true);
        return out = JVal::ofInt((int8_t)data[ca[1].i()]), true;
      }
      JHeader* dst = (JHeader*)ca[1].p();
      int32_t off = pRaw.size() == 3 ? ca[2].i() : 0;
      int32_t len = pRaw.size() == 3 ? ca[3].i() : dst->len;
      bbCheckRead(b, b->pos, len, false);
      memcpy((uint8_t*)(dst + 1) + off, data + b->pos, (size_t)len);
      b->pos += len;
      return out = ca[0], true;
    }
    if (mn == "put") {
      if (pRaw.size() == 1 && pRaw[0] == 'B') {
        bbCheckWrite(b, b->pos, 1, false);
        data[b->pos++] = (uint8_t)ca[1].i();
        return out = ca[0], true;
      }
      if (pRaw.size() == 2 && pRaw[0] == 'I') {
        bbCheckWrite(b, ca[1].i(), 1, true);
        data[ca[1].i()] = (uint8_t)ca[2].i();
        return out = ca[0], true;
      }
      JHeader* src = (JHeader*)ca[1].p();
      int32_t off = pRaw.size() == 3 ? ca[2].i() : 0;
      int32_t len = pRaw.size() == 3 ? ca[3].i() : src->len;
      bbCheckWrite(b, b->pos, len, false);
      memcpy(data + b->pos, (const uint8_t*)(src + 1) + off, (size_t)len);
      b->pos += len;
      return out = ca[0], true;
    }
    auto doGetPrim = [&](int sz) -> uint64_t {
      bool idx = !pRaw.empty();
      int32_t at = idx ? ca[1].i() : b->pos;
      bbCheckRead(b, at, sz, idx);
      uint64_t v = bbReadInt(data + at, sz, b->bigEndian != 0);
      if (!idx)
        b->pos += sz;
      return v;
    };
    auto doPutPrim = [&](int sz, uint64_t v, bool idx) {
      int32_t at = idx ? ca[1].i() : b->pos;
      bbCheckWrite(b, at, sz, idx);
      bbWriteInt(data + at, sz, v, b->bigEndian != 0);
      if (!idx)
        b->pos += sz;
    };
    if (mn == "getShort")
      return out = JVal::ofInt((int16_t)doGetPrim(2)), true;
    if (mn == "getChar")
      return out = JVal::ofInt((uint16_t)doGetPrim(2)), true;
    if (mn == "getInt")
      return out = JVal::ofInt((int32_t)doGetPrim(4)), true;
    if (mn == "getLong")
      return out = JVal::ofLong((int64_t)doGetPrim(8)), true;
    if (mn == "getFloat") {
      uint32_t bits = (uint32_t)doGetPrim(4);
      float fv = 0;
      memcpy(&fv, &bits, 4);
      return out = JVal::ofFloat(fv), true;
    }
    if (mn == "getDouble")
      return out = JVal{doGetPrim(8), JT_DOUBLE}, true;
    if (mn == "putShort" || mn == "putChar")
      return doPutPrim(2, (uint64_t)(pRaw.size() == 2 ? ca[2].i() : ca[1].i()), pRaw.size() == 2), out = ca[0], true;
    if (mn == "putInt")
      return doPutPrim(4, (uint64_t)(pRaw.size() == 2 ? ca[2].i() : ca[1].i()), pRaw.size() == 2), out = ca[0], true;
    if (mn == "putLong")
      return doPutPrim(8, (uint64_t)(pRaw.size() == 2 ? ca[2].l() : ca[1].l()), pRaw.size() == 2), out = ca[0], true;
    if (mn == "putFloat") {
      uint32_t bits = (uint32_t)(pRaw.size() == 2 ? ca[2].u : ca[1].u);
      return doPutPrim(4, bits, pRaw.size() == 2), out = ca[0], true;
    }
    if (mn == "putDouble") {
      uint64_t bits = pRaw.size() == 2 ? ca[2].u : ca[1].u;
      return doPutPrim(8, bits, pRaw.size() == 2), out = ca[0], true;
    }
    return false;
  }
  if (cn == "java/time/Instant") {
    if (mn == "now") {
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);
      return out = JVal::ofRef(makeInstant(ts.tv_sec, ts.tv_nsec)), true;
    }
    if (mn == "ofEpochMilli") {
      int64_t ms = ca[0].l();
      int64_t s = ms >= 0 ? ms / 1000 : (ms - 999) / 1000;
      return out = JVal::ofRef(makeInstant(s, (ms - s * 1000) * 1000000LL)), true;
    }
    if (mn == "ofEpochSecond")
      return out = JVal::ofRef(makeInstant(ca[0].l(), pRaw.size() == 2 ? ca[1].l() : 0)), true;
    auto* f = (JInstantFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getEpochSecond")
      return out = JVal::ofLong(f->seconds), true;
    if (mn == "getNano")
      return out = JVal::ofInt(f->nanos), true;
    if (mn == "toEpochMilli")
      return out = JVal::ofLong(f->seconds * 1000LL + f->nanos / 1000000LL), true;
    if (mn == "plusSeconds")
      return out = JVal::ofRef(makeInstant(f->seconds + ca[1].l(), f->nanos)), true;
    if (mn == "minusSeconds")
      return out = JVal::ofRef(makeInstant(f->seconds - ca[1].l(), f->nanos)), true;
    if (mn == "plusMillis")
      return out = JVal::ofRef(makeInstant(f->seconds + ca[1].l() / 1000, f->nanos + (ca[1].l() % 1000) * 1000000LL)), true;
    if (mn == "minusMillis")
      return out = JVal::ofRef(makeInstant(f->seconds - ca[1].l() / 1000, f->nanos - (ca[1].l() % 1000) * 1000000LL)), true;
    if (mn == "plusNanos")
      return out = JVal::ofRef(makeInstant(f->seconds, (int64_t)f->nanos + ca[1].l())), true;
    if (mn == "minusNanos")
      return out = JVal::ofRef(makeInstant(f->seconds, (int64_t)f->nanos - ca[1].l())), true;
    if (mn == "isBefore")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) < 0 ? 1 : 0), true;
    if (mn == "isAfter")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) > 0 ? 1 : 0), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p())), true;
    return false;
  }
  if (cn == "java/time/Duration") {
    if (mn == "ofNanos")
      return out = JVal::ofRef(makeDuration(0, ca[0].l())), true;
    if (mn == "ofMillis")
      return out = JVal::ofRef(makeDuration(ca[0].l() / 1000, (ca[0].l() % 1000) * 1000000LL)), true;
    if (mn == "ofSeconds")
      return out = JVal::ofRef(makeDuration(ca[0].l(), pRaw.size() == 2 ? ca[1].l() : 0)), true;
    if (mn == "ofMinutes")
      return out = JVal::ofRef(makeDuration(ca[0].l() * 60LL, 0)), true;
    if (mn == "ofHours")
      return out = JVal::ofRef(makeDuration(ca[0].l() * 3600LL, 0)), true;
    if (mn == "ofDays")
      return out = JVal::ofRef(makeDuration(ca[0].l() * 86400LL, 0)), true;
    if (mn == "between") {
      JHeader *a = (JHeader*)ca[0].p(), *b = (JHeader*)ca[1].p();
      if (a->cls == rt.clsInstant && b->cls == rt.clsInstant) {
        auto *fa = (JInstantFields*)(a + 1), *fb = (JInstantFields*)(b + 1);
        return out = JVal::ofRef(makeDuration(fb->seconds - fa->seconds, (int64_t)fb->nanos - fa->nanos)), true;
      }
      if (a->cls == rt.clsLocalTime && b->cls == rt.clsLocalTime) {
        auto *fa = (JLocalTimeFields*)(a + 1), *fb = (JLocalTimeFields*)(b + 1);
        int64_t sa = fa->hour * 3600LL + fa->minute * 60LL + fa->second;
        int64_t sb = fb->hour * 3600LL + fb->minute * 60LL + fb->second;
        return out = JVal::ofRef(makeDuration(sb - sa, (int64_t)fb->nano - fa->nano)), true;
      }
      if (a->cls == rt.clsLocalDateTime && b->cls == rt.clsLocalDateTime) {
        auto *fa = (JLocalDateTimeFields*)(a + 1), *fb = (JLocalDateTimeFields*)(b + 1);
        int64_t sa = daysFromCivil(fa->year, fa->month, fa->day) * 86400LL + fa->hour * 3600LL + fa->minute * 60LL + fa->second;
        int64_t sb = daysFromCivil(fb->year, fb->month, fb->day) * 86400LL + fb->hour * 3600LL + fb->minute * 60LL + fb->second;
        return out = JVal::ofRef(makeDuration(sb - sa, (int64_t)fb->nano - fa->nano)), true;
      }
      jvmThrowNew("java/time/DateTimeException", "Unsupported Duration.between");
    }
    auto* f = (JInstantFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "toMillis")
      return out = JVal::ofLong(f->seconds * 1000LL + f->nanos / 1000000LL), true;
    if (mn == "toSeconds" || mn == "getSeconds")
      return out = JVal::ofLong(f->seconds), true;
    if (mn == "getNano")
      return out = JVal::ofInt(f->nanos), true;
    if (mn == "toNanos")
      return out = JVal::ofLong(f->seconds * 1000000000LL + f->nanos), true;
    if (mn == "toMinutes")
      return out = JVal::ofLong(f->seconds / 60LL), true;
    if (mn == "toHours")
      return out = JVal::ofLong(f->seconds / 3600LL), true;
    if (mn == "toDays")
      return out = JVal::ofLong(f->seconds / 86400LL), true;
    if (mn == "plus") {
      auto* o = (JInstantFields*)((JHeader*)ca[1].p() + 1);
      return out = JVal::ofRef(makeDuration(f->seconds + o->seconds, (int64_t)f->nanos + o->nanos)), true;
    }
    if (mn == "minus") {
      auto* o = (JInstantFields*)((JHeader*)ca[1].p() + 1);
      return out = JVal::ofRef(makeDuration(f->seconds - o->seconds, (int64_t)f->nanos - o->nanos)), true;
    }
    if (mn == "isNegative")
      return out = JVal::ofInt(f->seconds < 0 ? 1 : 0), true;
    if (mn == "isZero")
      return out = JVal::ofInt(f->seconds == 0 && f->nanos == 0 ? 1 : 0), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p())), true;
    return false;
  }
  if (cn == "java/time/DayOfWeek") {
    if (mn == "of")
      return out = JVal::ofRef(getDayOfWeekObj(ca[0].i())), true;
    if (mn == "getValue")
      return out = JVal::ofInt(jvmEnumOrdinal(ca[0].p()) + 1), true;
    return false;
  }
  if (cn == "java/time/LocalDate") {
    if (mn == "of")
      return out = JVal::ofRef(makeLocalDate(ca[0].i(), ca[1].i(), ca[2].i())), true;
    if (mn == "ofEpochDay") {
      int32_t y, m, d;
      civilFromDays(ca[0].l(), y, m, d);
      return out = JVal::ofRef(makeLocalDate(y, m, d)), true;
    }
    if (mn == "now") {
      time_t t = time(nullptr);
      struct tm lt;
      localtime_r(&t, &lt);
      return out = JVal::ofRef(makeLocalDate(lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday)), true;
    }
    if (mn == "parse") {
      std::string s = objectToStdString(ca[0].p());
      int32_t y = 0, m = 0, d = 0, hh = 0, mi = 0, ss = 0, ns = 0;
      bool ok = pRaw.size() == 2 ? dtfParseFields(ca[1].p(), s, y, m, d, hh, mi, ss, ns) : parseIsoDateStr(s, y, m, d);
      if (!ok)
        jvmThrowNew("java/time/format/DateTimeParseException", s);
      return out = JVal::ofRef(makeLocalDate(y, m, d)), true;
    }
    auto* f = (JLocalDateFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getYear")
      return out = JVal::ofInt(f->year), true;
    if (mn == "getMonthValue")
      return out = JVal::ofInt(f->month), true;
    if (mn == "getDayOfMonth")
      return out = JVal::ofInt(f->day), true;
    if (mn == "getDayOfWeek")
      return out = JVal::ofRef(getDayOfWeekObj(dayOfWeekFromEpochDay(daysFromCivil(f->year, f->month, f->day)))), true;
    if (mn == "isLeapYear")
      return out = JVal::ofInt(isLeapYearGreg(f->year) ? 1 : 0), true;
    if (mn == "lengthOfMonth")
      return out = JVal::ofInt(daysInMonthGreg(f->year, f->month)), true;
    if (mn == "toEpochDay")
      return out = JVal::ofLong(daysFromCivil(f->year, f->month, f->day)), true;
    if (mn == "plusDays" || mn == "minusDays") {
      int64_t delta = mn == "plusDays" ? ca[1].l() : -ca[1].l();
      int32_t y, m, d;
      civilFromDays(daysFromCivil(f->year, f->month, f->day) + delta, y, m, d);
      return out = JVal::ofRef(makeLocalDate(y, m, d)), true;
    }
    if (mn == "plusMonths" || mn == "minusMonths") {
      int64_t delta = mn == "plusMonths" ? ca[1].l() : -ca[1].l();
      int64_t tot = (int64_t)f->year * 12 + (f->month - 1) + delta;
      int64_t ny = tot >= 0 ? tot / 12 : (tot - 11) / 12;
      int32_t nm = (int32_t)(tot - ny * 12) + 1;
      int32_t nd = std::min(f->day, daysInMonthGreg(ny, nm));
      return out = JVal::ofRef(makeLocalDate((int32_t)ny, nm, nd)), true;
    }
    if (mn == "plusYears" || mn == "minusYears") {
      int64_t ny = f->year + (mn == "plusYears" ? ca[1].l() : -ca[1].l());
      return out = JVal::ofRef(makeLocalDate((int32_t)ny, f->month, std::min(f->day, daysInMonthGreg(ny, f->month)))), true;
    }
    if (mn == "plus" || mn == "minus") {
      auto* pf = (JPeriodFields*)((JHeader*)ca[1].p() + 1);
      int32_t sgn = mn == "plus" ? 1 : -1;
      int64_t tot = (int64_t)(f->year + sgn * pf->years) * 12 + (f->month - 1) + sgn * pf->months;
      int64_t ny = tot >= 0 ? tot / 12 : (tot - 11) / 12;
      int32_t nm = (int32_t)(tot - ny * 12) + 1;
      int32_t nd = std::min(f->day, daysInMonthGreg(ny, nm));
      int32_t ry, rm, rd;
      civilFromDays(daysFromCivil(ny, nm, nd) + (int64_t)sgn * pf->days, ry, rm, rd);
      return out = JVal::ofRef(makeLocalDate(ry, rm, rd)), true;
    }
    if (mn == "isBefore")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) < 0 ? 1 : 0), true;
    if (mn == "isAfter")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) > 0 ? 1 : 0), true;
    if (mn == "isEqual")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) == 0 ? 1 : 0), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p())), true;
    if (mn == "atTime") {
      if (pRaw.size() == 1) {
        auto* tf = (JLocalTimeFields*)((JHeader*)ca[1].p() + 1);
        return out = JVal::ofRef(makeLocalDateTime(f->year, f->month, f->day, tf->hour, tf->minute, tf->second, tf->nano)), true;
      }
      return out = JVal::ofRef(makeLocalDateTime(f->year, f->month, f->day, ca[1].i(), ca[2].i(), pRaw.size() >= 3 ? ca[3].i() : 0, 0)), true;
    }
    if (mn == "atStartOfDay")
      return out = JVal::ofRef(makeLocalDateTime(f->year, f->month, f->day, 0, 0, 0, 0)), true;
    if (mn == "format") {
      std::string s = dtfFormat(ca[1].p(), ca[0].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
    return false;
  }
  if (cn == "java/time/LocalTime") {
    if (mn == "of")
      return out = JVal::ofRef(makeLocalTime(ca[0].i(), ca[1].i(), pRaw.size() >= 3 ? ca[2].i() : 0, pRaw.size() >= 4 ? ca[3].i() : 0)), true;
    if (mn == "now") {
      time_t t = time(nullptr);
      struct tm lt;
      localtime_r(&t, &lt);
      return out = JVal::ofRef(makeLocalTime(lt.tm_hour, lt.tm_min, lt.tm_sec, 0)), true;
    }
    if (mn == "parse") {
      std::string s = objectToStdString(ca[0].p());
      int32_t y = 0, m = 0, d = 0, hh = 0, mi = 0, ss = 0, ns = 0;
      bool ok = pRaw.size() == 2 ? dtfParseFields(ca[1].p(), s, y, m, d, hh, mi, ss, ns) : parseIsoTimeStr(s, hh, mi, ss, ns);
      if (!ok)
        jvmThrowNew("java/time/format/DateTimeParseException", s);
      return out = JVal::ofRef(makeLocalTime(hh, mi, ss, ns)), true;
    }
    auto* f = (JLocalTimeFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getHour")
      return out = JVal::ofInt(f->hour), true;
    if (mn == "getMinute")
      return out = JVal::ofInt(f->minute), true;
    if (mn == "getSecond")
      return out = JVal::ofInt(f->second), true;
    if (mn == "getNano")
      return out = JVal::ofInt(f->nano), true;
    if (mn == "toSecondOfDay")
      return out = JVal::ofInt(f->hour * 3600 + f->minute * 60 + f->second), true;
    if (mn == "plusHours" || mn == "plusMinutes" || mn == "plusSeconds" ||
        mn == "minusHours" || mn == "minusMinutes" || mn == "minusSeconds") {
      int64_t mul = (mn.find("Hours") != std::string::npos) ? 3600LL : (mn.find("Minutes") != std::string::npos ? 60LL : 1LL);
      int64_t sgn = mn[0] == 'p' ? 1 : -1;
      int64_t sod = (f->hour * 3600LL + f->minute * 60LL + f->second + sgn * ca[1].l() * mul) % 86400LL;
      if (sod < 0)
        sod += 86400LL;
      return out = JVal::ofRef(makeLocalTime((int32_t)(sod / 3600), (int32_t)((sod % 3600) / 60), (int32_t)(sod % 60), f->nano)), true;
    }
    if (mn == "isBefore")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) < 0 ? 1 : 0), true;
    if (mn == "isAfter")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) > 0 ? 1 : 0), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p())), true;
    if (mn == "format") {
      std::string s = dtfFormat(ca[1].p(), ca[0].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
    return false;
  }
  if (cn == "java/time/LocalDateTime") {
    if (mn == "of") {
      if (pRaw.size() == 2) {
        auto* df = (JLocalDateFields*)((JHeader*)ca[0].p() + 1);
        auto* tf = (JLocalTimeFields*)((JHeader*)ca[1].p() + 1);
        return out = JVal::ofRef(makeLocalDateTime(df->year, df->month, df->day, tf->hour, tf->minute, tf->second, tf->nano)), true;
      }
      return out = JVal::ofRef(makeLocalDateTime(ca[0].i(), ca[1].i(), ca[2].i(), ca[3].i(), ca[4].i(),
                                                 pRaw.size() >= 6 ? ca[5].i() : 0, pRaw.size() >= 7 ? ca[6].i() : 0)),
             true;
    }
    if (mn == "now") {
      time_t t = time(nullptr);
      struct tm lt;
      localtime_r(&t, &lt);
      return out = JVal::ofRef(makeLocalDateTime(lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday, lt.tm_hour, lt.tm_min, lt.tm_sec, 0)), true;
    }
    if (mn == "parse") {
      std::string s = objectToStdString(ca[0].p());
      int32_t y = 0, m = 0, d = 0, hh = 0, mi = 0, ss = 0, ns = 0;
      bool ok = false;
      if (pRaw.size() == 2)
        ok = dtfParseFields(ca[1].p(), s, y, m, d, hh, mi, ss, ns);
      else {
        size_t tp = s.find('T');
        ok = tp != std::string::npos && parseIsoDateStr(s.substr(0, tp), y, m, d) && parseIsoTimeStr(s.substr(tp + 1), hh, mi, ss, ns);
      }
      if (!ok)
        jvmThrowNew("java/time/format/DateTimeParseException", s);
      return out = JVal::ofRef(makeLocalDateTime(y, m, d, hh, mi, ss, ns)), true;
    }
    auto* f = (JLocalDateTimeFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getYear")
      return out = JVal::ofInt(f->year), true;
    if (mn == "getMonthValue")
      return out = JVal::ofInt(f->month), true;
    if (mn == "getDayOfMonth")
      return out = JVal::ofInt(f->day), true;
    if (mn == "getDayOfWeek")
      return out = JVal::ofRef(getDayOfWeekObj(dayOfWeekFromEpochDay(daysFromCivil(f->year, f->month, f->day)))), true;
    if (mn == "getHour")
      return out = JVal::ofInt(f->hour), true;
    if (mn == "getMinute")
      return out = JVal::ofInt(f->minute), true;
    if (mn == "getSecond")
      return out = JVal::ofInt(f->second), true;
    if (mn == "getNano")
      return out = JVal::ofInt(f->nano), true;
    if (mn == "toLocalDate")
      return out = JVal::ofRef(makeLocalDate(f->year, f->month, f->day)), true;
    if (mn == "toLocalTime")
      return out = JVal::ofRef(makeLocalTime(f->hour, f->minute, f->second, f->nano)), true;
    if (mn == "plusDays" || mn == "minusDays" || mn == "plusHours" || mn == "minusHours" ||
        mn == "plusMinutes" || mn == "minusMinutes" || mn == "plusSeconds" || mn == "minusSeconds") {
      int64_t mul = (mn.find("Days") != std::string::npos) ? 86400LL : (mn.find("Hours") != std::string::npos ? 3600LL : (mn.find("Minutes") != std::string::npos ? 60LL : 1LL));
      int64_t sgn = mn[0] == 'p' ? 1 : -1;
      int64_t tot = daysFromCivil(f->year, f->month, f->day) * 86400LL + f->hour * 3600LL + f->minute * 60LL + f->second + sgn * ca[1].l() * mul;
      int64_t ed = tot >= 0 ? tot / 86400LL : (tot - 86399LL) / 86400LL;
      int64_t sod = tot - ed * 86400LL;
      int32_t y, m, d;
      civilFromDays(ed, y, m, d);
      return out = JVal::ofRef(makeLocalDateTime(y, m, d, (int32_t)(sod / 3600), (int32_t)((sod % 3600) / 60), (int32_t)(sod % 60), f->nano)), true;
    }
    if (mn == "isBefore")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) < 0 ? 1 : 0), true;
    if (mn == "isAfter")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p()) > 0 ? 1 : 0), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmCompareObjects(ca[0].p(), ca[1].p())), true;
    if (mn == "format") {
      std::string s = dtfFormat(ca[1].p(), ca[0].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
    return false;
  }
  if (cn == "java/time/Period") {
    if (mn == "of")
      return out = JVal::ofRef(makePeriod(ca[0].i(), ca[1].i(), ca[2].i())), true;
    if (mn == "ofYears")
      return out = JVal::ofRef(makePeriod(ca[0].i(), 0, 0)), true;
    if (mn == "ofMonths")
      return out = JVal::ofRef(makePeriod(0, ca[0].i(), 0)), true;
    if (mn == "ofDays")
      return out = JVal::ofRef(makePeriod(0, 0, ca[0].i())), true;
    if (mn == "between") {
      auto *a = (JLocalDateFields*)((JHeader*)ca[0].p() + 1), *b = (JLocalDateFields*)((JHeader*)ca[1].p() + 1);
      int64_t totalM = (int64_t)(b->year - a->year) * 12 + (b->month - a->month);
      int32_t days = b->day - a->day;
      if (totalM > 0 && days < 0) {
        totalM--;
        int64_t tm = (int64_t)a->year * 12 + (a->month - 1) + totalM;
        int64_t ny = tm >= 0 ? tm / 12 : (tm - 11) / 12;
        int32_t nm = (int32_t)(tm - ny * 12) + 1;
        int32_t nd = std::min(a->day, daysInMonthGreg(ny, nm));
        days = (int32_t)(daysFromCivil(b->year, b->month, b->day) - daysFromCivil(ny, nm, nd));
      } else if (totalM < 0 && days > 0) {
        totalM++;
        days -= daysInMonthGreg(b->year, b->month);
      }
      return out = JVal::ofRef(makePeriod((int32_t)(totalM / 12), (int32_t)(totalM % 12), days)), true;
    }
    auto* f = (JPeriodFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getYears")
      return out = JVal::ofInt(f->years), true;
    if (mn == "getMonths")
      return out = JVal::ofInt(f->months), true;
    if (mn == "getDays")
      return out = JVal::ofInt(f->days), true;
    if (mn == "isZero")
      return out = JVal::ofInt(f->years == 0 && f->months == 0 && f->days == 0 ? 1 : 0), true;
    if (mn == "isNegative")
      return out = JVal::ofInt(f->years < 0 || f->months < 0 || f->days < 0 ? 1 : 0), true;
    if (mn == "plus" || mn == "minus") {
      auto* o = (JPeriodFields*)((JHeader*)ca[1].p() + 1);
      int32_t s = mn == "plus" ? 1 : -1;
      return out = JVal::ofRef(makePeriod(f->years + s * o->years, f->months + s * o->months, f->days + s * o->days)), true;
    }
    return false;
  }
  if (cn == "java/time/format/DateTimeFormatter") {
    if (mn == "ofPattern") {
      JHeader* d = jvmNewObjRaw(rt.clsDateTimeFormatter);
      auto* f = (JDtfFields*)(d + 1);
      f->pattern = (JHeader*)ca[0].p();
      f->kind = 0;
      return out = JVal::ofRef(d), true;
    }
    if (mn == "format") {
      std::string s = dtfFormat(ca[0].p(), ca[1].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
    return false;
  }
  (void)md;
  return false;
}

__attribute__((noinline)) static bool tryBuiltinBigDecAndZip(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                                                             const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  if (cn == "java/math/BigDecimal") {
    if (mn == "<init>") {
      if (pRaw.size() == 1 && pRaw[0] == 'I') {
        JBigDecFields* b = bdBody(ca[0].p());
        b->intVal = biFromVm(VmBigInt::fromI64(ca[1].i()));
        b->scale = 0;
      } else if (pRaw.size() == 1 && pRaw[0] == 'J') {
        JBigDecFields* b = bdBody(ca[0].p());
        b->intVal = biFromVm(VmBigInt::fromI64(ca[1].l()));
        b->scale = 0;
      } else if (pRaw.size() == 1 && pRaw[0] == 'D') {
        bdInitFromString(ca[0].p(), javaDoubleToString(ca[1].d()));
      } else if (pRaw.size() >= 1 && ((JHeader*)ca[1].p())->cls == rt.clsBigInteger) {
        JBigDecFields* b = bdBody(ca[0].p());
        b->intVal = (JHeader*)ca[1].p();
        b->scale = pRaw.size() >= 2 ? ca[2].i() : 0;
      } else {
        bdInitFromString(ca[0].p(), jstrToStd(ca[1].p()));
      }
      return true;
    }
    if (mn == "valueOf") {
      if (pRaw[0] == 'D') {
        JHeader* h = jvmNewObjRaw(rt.clsBigDecimal);
        bdInitFromString(h, javaDoubleToString(ca[0].d()));
        return out = JVal::ofRef(h), true;
      }
      return out = JVal::ofRef(bdMake(VmBigInt::fromI64(ca[0].l()), pRaw.size() >= 2 ? ca[1].i() : 0)), true;
    }
    if (mn == "add")
      return out = JVal::ofRef(bdAddSub(ca[0].p(), ca[1].p(), false)), true;
    if (mn == "subtract")
      return out = JVal::ofRef(bdAddSub(ca[0].p(), ca[1].p(), true)), true;
    if (mn == "multiply")
      return out = JVal::ofRef(bdMake(VmBigInt::mul(bdUnscaled(ca[0].p()), bdUnscaled(ca[1].p())),
                                      bdBody(ca[0].p())->scale + bdBody(ca[1].p())->scale)),
             true;
    if (mn == "divide") {
      if (pRaw.size() == 1) {
        // Exact terminating division: try preferred scale, then extend up to 34 digits if needed.
        JBigDecFields *ba = bdBody(ca[0].p()), *bb = bdBody(ca[1].p());
        VmBigInt ua = bdUnscaled(ca[0].p()), ub = bdUnscaled(ca[1].p());
        if (ub.isZero())
          jvmThrowNew("java/lang/ArithmeticException", "Division by zero");
        int32_t pref = ba->scale - bb->scale;
        for (int32_t extra = 0; extra <= 34; extra++) {
          VmBigInt num = extra > 0 ? VmBigInt::mul(ua, bdPow10(extra)) : ua;
          VmBigInt q, r;
          VmBigInt::divMod(num, ub, q, r);
          if (r.isZero())
            return out = JVal::ofRef(bdMake(q, pref + extra)), true;
        }
        jvmThrowNew("java/lang/ArithmeticException", "Non-terminating decimal expansion");
      }
      if (pRaw.size() == 2) {
        int32_t rm = pRaw[1] == 'I' ? ca[2].i() : jvmEnumOrdinal(ca[2].p());
        return out = JVal::ofRef(bdDivide(ca[0].p(), ca[1].p(), bdBody(ca[0].p())->scale, rm)), true;
      }
      int32_t rm = pRaw[2] == 'I' ? ca[3].i() : jvmEnumOrdinal(ca[3].p());
      return out = JVal::ofRef(bdDivide(ca[0].p(), ca[1].p(), ca[2].i(), rm)), true;
    }
    if (mn == "setScale") {
      int32_t rm = pRaw.size() == 1 ? 7 : (pRaw[1] == 'I' ? ca[2].i() : jvmEnumOrdinal(ca[2].p()));
      return out = JVal::ofRef(bdSetScale(ca[0].p(), ca[1].i(), rm)), true;
    }
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmBigDecCompareTo(ca[0].p(), ca[1].p())), true;
    if (mn == "negate")
      return out = JVal::ofRef(bdMake(VmBigInt::negate(bdUnscaled(ca[0].p())), bdBody(ca[0].p())->scale)), true;
    if (mn == "abs")
      return out = JVal::ofRef(bdMake(VmBigInt::abs(bdUnscaled(ca[0].p())), bdBody(ca[0].p())->scale)), true;
    if (mn == "scale")
      return out = JVal::ofInt(bdBody(ca[0].p())->scale), true;
    if (mn == "unscaledValue")
      return out = JVal::ofRef(bdBody(ca[0].p())->intVal), true;
    if (mn == "doubleValue")
      return out = JVal::ofDouble(jvmBigDecDoubleValue(ca[0].p())), true;
    if (mn == "floatValue")
      return out = JVal::ofFloat((float)jvmBigDecDoubleValue(ca[0].p())), true;
    if (mn == "intValue")
      return out = JVal::ofInt((int32_t)jvmBigDecLongValue(ca[0].p())), true;
    if (mn == "longValue")
      return out = JVal::ofLong(jvmBigDecLongValue(ca[0].p())), true;
    if (mn == "toPlainString") {
      std::string s = jvmBigDecToPlainString(ca[0].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
    if (mn == "toString") {
      std::string s = jvmBigDecToString(ca[0].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
    return false;
  }
  if (cn == "java/util/zip/CRC32" || cn == "java/util/zip/Adler32") {
    bool isCrc = (cn == "java/util/zip/CRC32");
    uint32_t* val = (uint32_t*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>" || mn == "reset")
      return *val = isCrc ? 0u : 1u, true;
    if (mn == "getValue")
      return out = JVal::ofLong((int64_t)*val), true;
    if (mn == "update") {
      if (pRaw[0] == 'I') {
        uint8_t b = (uint8_t)ca[1].i();
        *val = isCrc ? crc32Update(*val, &b, 1) : adler32Update(*val, &b, 1);
      } else {
        JHeader* arr = (JHeader*)ca[1].p();
        int32_t off = pRaw.size() == 3 ? ca[2].i() : 0;
        int32_t len = pRaw.size() == 3 ? ca[3].i() : arr->len;
        const uint8_t* p = (const uint8_t*)(arr + 1) + off;
        *val = isCrc ? crc32Update(*val, p, (size_t)len) : adler32Update(*val, p, (size_t)len);
      }
      return true;
    }
    return false;
  }
  if (cn == "java/util/zip/GZIPInputStream") {
    if (mn == "<init>")
      return jvmGzipInInit(ca[0].p(), ca[1].p()), true;
    if (mn == "read") {
      if (pRaw.empty())
        return out = JVal::ofInt(jvmStreamReadByte(ca[0].p())), true;
      if (pRaw.size() == 1)
        return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), 0, ((JHeader*)ca[1].p())->len)), true;
      return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), ca[2].i(), ca[3].i())), true;
    }
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
    return false;
  }
  if (cn == "java/util/zip/GZIPOutputStream") {
    if (mn == "<init>") {
      auto* g = (JGzipOutFields*)((JHeader*)ca[0].p() + 1);
      g->out = (JHeader*)ca[1].p();
      g->buf = (JHeader*)jvmNewArray(8, 64);
      g->count = 0;
      g->finished = 0;
      return true;
    }
    if (mn == "write") {
      if (pRaw[0] == 'I') {
        uint8_t b = (uint8_t)ca[1].i();
        jvmGzipWriteBytes(ca[0].p(), &b, 1);
      } else if (pRaw.size() == 1) {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmGzipWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1), (size_t)arr->len);
      } else {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmGzipWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1) + ca[2].i(), (size_t)ca[3].i());
      }
      return true;
    }
    if (mn == "finish")
      return jvmGzipFinish(ca[0].p()), true;
    if (mn == "flush")
      return true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
    return false;
  }
  (void)rt;
  (void)md;
  return false;
}

static bool tryBuiltinCall(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                           const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  if (cn.empty() || (cn[0] != '[' && (cn.size() < 5 || std::string_view(cn).substr(0, 5) != "java/")))
    return false;
  if (const BuiltinDesc* bd = findBuiltinDesc(cn, mn, md, pRaw))
    return callBuiltinInterp(*bd, ca, out), true;
  if (cn.rfind("java/util/concurrent/", 0) == 0)
    return tryBuiltinConcurrent(rt, cn, mn, md, ca, pRaw, out);
  if (cn.rfind("java/nio/", 0) == 0 || cn.rfind("java/time/", 0) == 0)
    return tryBuiltinNioAndTime(rt, cn, mn, md, ca, pRaw, out);
  if (cn == "java/math/BigDecimal" || cn.rfind("java/util/zip/", 0) == 0)
    return tryBuiltinBigDecAndZip(rt, cn, mn, md, ca, pRaw, out);
  if (tryBuiltinStreamAndColl(rt, cn, mn, md, ca, pRaw, out))
    return true;
  if (cn == "java/lang/Object") {
    if (mn == "<init>")
      return true;
    if (mn == "clone" && ca[0].p() && ((JHeader*)ca[0].p())->cls && ((JHeader*)ca[0].p())->cls->isArray)
      return out = JVal::ofRef(jvmArrayClone(ca[0].p())), true;
    if (mn == "wait") {
      jvmObjWait(ca[0].p(), pRaw.empty() ? 0 : ca[1].l());
      return true;
    }
    if (mn == "notify")
      return jvmObjNotify(ca[0].p(), false), true;
    if (mn == "notifyAll")
      return jvmObjNotify(ca[0].p(), true), true;
  } else if (!cn.empty() && cn[0] == '[' && mn == "clone") {
    return out = JVal::ofRef(jvmArrayClone(ca[0].p())), true;
  } else if (cn == "java/lang/Class") {
    if (mn == "getSuperclass") {
      JClass* tc = classObjTarget(ca[0].p());
      return out = JVal::ofRef(tc && !tc->isInterface && !tc->isPrimitive ? jvmClassObj(tc->superCls) : nullptr), true;
    }
    if (mn == "getInterfaces") {
      JClass* tc = classObjTarget(ca[0].p());
      JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Class;"), (int32_t)tc->interfaces.size());
      JHeader** el = (JHeader**)(arr + 1);
      for (size_t i = 0; i < tc->interfaces.size(); i++)
        el[i] = jvmClassObj(tc->interfaces[i]);
      return out = JVal::ofRef(arr), true;
    }
    if (mn == "isInstance") {
      JClass* tc = classObjTarget(ca[0].p());
      return out = JVal::ofInt(jvmInstanceOf(ca[1].p(), tc)), true;
    }
    if (mn == "isAssignableFrom") {
      JClass* tc = classObjTarget(ca[0].p());
      JClass* other = classObjTarget(ca[1].p());
      return out = JVal::ofInt(rt.isAssignableFrom(tc, other) ? 1 : 0), true;
    }
    if (mn == "isArray")
      return out = JVal::ofInt(classObjTarget(ca[0].p())->isArray ? 1 : 0), true;
    if (mn == "isPrimitive")
      return out = JVal::ofInt(classObjTarget(ca[0].p())->isPrimitive ? 1 : 0), true;
    if (mn == "isInterface")
      return out = JVal::ofInt(classObjTarget(ca[0].p())->isInterface ? 1 : 0), true;
    if (mn == "getDeclaredFields" || mn == "getFields") {
      JClass* tc = classObjTarget(ca[0].p());
      JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/reflect/Field;"), (int32_t)tc->fields.size());
      JHeader** el = (JHeader**)(arr + 1);
      for (size_t i = 0; i < tc->fields.size(); i++)
        el[i] = makeReflectField(tc, &tc->fields[i]);
      return out = JVal::ofRef(arr), true;
    }
    if (mn == "getDeclaredField" || mn == "getField") {
      JClass* tc = classObjTarget(ca[0].p());
      std::string fn = jstrToStd(ca[1].p());
      JClass* owner = nullptr;
      JField* fld = mn == "getDeclaredField" ? nullptr : rt.findField(tc, fn, &owner);
      if (mn == "getDeclaredField") {
        for (JField& f : tc->fields)
          if (f.name == fn) {
            fld = &f;
            owner = tc;
            break;
          }
      }
      if (!fld)
        jvmThrowNew("java/lang/NoSuchFieldException", fn);
      return out = JVal::ofRef(makeReflectField(owner, fld)), true;
    }
    if (mn == "getDeclaredMethods" || mn == "getMethods") {
      JClass* tc = classObjTarget(ca[0].p());
      std::vector<JHeader*> ms;
      for (JMethod& m : tc->methods)
        if (m.name != "<init>" && m.name != "<clinit>")
          ms.push_back(makeReflectMethod(tc, &m));
      JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/reflect/Method;"), (int32_t)ms.size());
      JHeader** el = (JHeader**)(arr + 1);
      for (size_t i = 0; i < ms.size(); i++)
        el[i] = ms[i];
      return out = JVal::ofRef(arr), true;
    }
    if (mn == "getMethod" || mn == "getDeclaredMethod") {
      JClass* tc = classObjTarget(ca[0].p());
      std::string mname = jstrToStd(ca[1].p());
      JHeader* ptypes = pRaw.size() >= 2 ? (JHeader*)ca[2].p() : nullptr;
      for (JClass* cur = tc; cur; cur = (mn == "getMethod" ? cur->superCls : nullptr)) {
        for (JMethod& m : cur->methods)
          if (m.name == mname && methodParamsMatch(rt, m, ptypes))
            return out = JVal::ofRef(makeReflectMethod(cur, &m)), true;
      }
      jvmThrowNew("java/lang/NoSuchMethodException", tc->name + "." + mname);
    }
    if (mn == "getDeclaredConstructor" || mn == "getConstructor") {
      JClass* tc = classObjTarget(ca[0].p());
      JHeader* ptypes = pRaw.size() >= 1 ? (JHeader*)ca[1].p() : nullptr;
      for (JMethod& m : tc->methods)
        if (m.name == "<init>" && methodParamsMatch(rt, m, ptypes))
          return out = JVal::ofRef(makeReflectCtor(tc, &m)), true;
      jvmThrowNew("java/lang/NoSuchMethodException", tc->name + ".<init>");
    }
    if (mn == "newInstance") {
      JClass* tc = classObjTarget(ca[0].p());
      jvmEnsureClinit(rt, tc);
      JMethod* ctor = rt.findOwnMethod(tc, "<init>", "()V");
      if (!ctor)
        jvmThrowNew("java/lang/InstantiationException", tc->name);
      JHeader* inst = jvmNewObjRaw(tc);
      invokeMethod(rt, *tc, *ctor, {JVal::ofRef(inst)});
      return out = JVal::ofRef(inst), true;
    }
    if (mn == "getDeclaredAnnotations" || mn == "getAnnotations")
      return out = JVal::ofRef(jvmAnnoArrayFromVec(classObjTarget(ca[0].p())->annotations)), true;
    if (mn == "getAnnotation" || mn == "getDeclaredAnnotation")
      return out = JVal::ofRef(jvmFindAnnoInVec(classObjTarget(ca[0].p())->annotations, classObjTarget(ca[1].p()))), true;
    if (mn == "isAnnotationPresent")
      return out = JVal::ofInt(jvmFindAnnoInVec(classObjTarget(ca[0].p())->annotations, classObjTarget(ca[1].p())) ? 1 : 0), true;
  } else if (cn == "java/lang/reflect/Method") {
    JReflectFields* rf = (JReflectFields*)((JHeader*)ca[0].p() + 1);
    JMethod* m = (JMethod*)(uintptr_t)rf->ptr;
    if (mn == "invoke")
      return out = JVal::ofRef(jvmReflectMethodInvoke(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "getName")
      return out = JVal::ofRef(jvmNewString(m->name.data(), m->name.size())), true;
    if (mn == "getParameterCount")
      return out = JVal::ofInt((int32_t)m->params.size()), true;
    if (mn == "getReturnType") {
      size_t rp = m->desc.find(')');
      size_t pos = rp != std::string::npos ? rp + 1 : m->desc.size();
      return out = JVal::ofRef(jvmClassObj(descriptorToClass(rt, m->desc, pos))), true;
    }
    if (mn == "getParameterTypes") {
      JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Class;"), (int32_t)m->params.size());
      JHeader** el = (JHeader**)(arr + 1);
      size_t pos = 1;
      for (size_t i = 0; i < m->params.size(); i++)
        el[i] = jvmClassObj(descriptorToClass(rt, m->desc, pos));
      return out = JVal::ofRef(arr), true;
    }
    if (mn == "setAccessible")
      return rf->accessible = ca[1].i() ? 1 : 0, true;
    if (mn == "getDeclaredAnnotations" || mn == "getAnnotations")
      return out = JVal::ofRef(jvmAnnoArrayFromVec(m->annotations)), true;
    if (mn == "getAnnotation" || mn == "getDeclaredAnnotation")
      return out = JVal::ofRef(jvmFindAnnoInVec(m->annotations, classObjTarget(ca[1].p()))), true;
    if (mn == "isAnnotationPresent")
      return out = JVal::ofInt(jvmFindAnnoInVec(m->annotations, classObjTarget(ca[1].p())) ? 1 : 0), true;
  } else if (cn == "java/lang/reflect/Field") {
    JReflectFields* rf = (JReflectFields*)((JHeader*)ca[0].p() + 1);
    JField* fld = (JField*)(uintptr_t)rf->ptr;
    if (mn == "getDeclaredAnnotations" || mn == "getAnnotations")
      return out = JVal::ofRef(jvmAnnoArrayFromVec(fld->annotations)), true;
    if (mn == "getAnnotation" || mn == "getDeclaredAnnotation")
      return out = JVal::ofRef(jvmFindAnnoInVec(fld->annotations, classObjTarget(ca[1].p()))), true;
    if (mn == "isAnnotationPresent")
      return out = JVal::ofInt(jvmFindAnnoInVec(fld->annotations, classObjTarget(ca[1].p())) ? 1 : 0), true;
    if (mn == "get")
      return out = JVal::ofRef(jvmReflectFieldGet(ca[0].p(), ca[1].p())), true;
    if (mn == "set")
      return jvmReflectFieldSet(ca[0].p(), ca[1].p(), ca[2].p()), true;
    if (mn == "getInt")
      return out = JVal::ofInt(jvmReflectFieldGetInt(ca[0].p(), ca[1].p())), true;
    if (mn == "setInt")
      return jvmReflectFieldSetInt(ca[0].p(), ca[1].p(), ca[2].i()), true;
    if (mn == "getLong") {
      JField* f2 = nullptr;
      uint8_t* addr = reflectFieldAddr(ca[0].p(), ca[1].p(), f2);
      int64_t v = 0;
      memcpy(&v, addr, 8);
      return out = JVal::ofLong(v), true;
    }
    if (mn == "setLong") {
      JField* f2 = nullptr;
      uint8_t* addr = reflectFieldAddr(ca[0].p(), ca[1].p(), f2);
      int64_t v = ca[2].l();
      memcpy(addr, &v, 8);
      return true;
    }
    if (mn == "getDouble")
      return out = JVal::ofDouble(jvmReflectFieldGetDouble(ca[0].p(), ca[1].p())), true;
    if (mn == "setDouble")
      return jvmReflectFieldSetDouble(ca[0].p(), ca[1].p(), ca[2].d()), true;
    if (mn == "getName")
      return out = JVal::ofRef(jvmNewString(fld->name.data(), fld->name.size())), true;
    if (mn == "getType") {
      size_t pos = 0;
      return out = JVal::ofRef(jvmClassObj(descriptorToClass(rt, fld->desc, pos))), true;
    }
    if (mn == "setAccessible")
      return rf->accessible = ca[1].i() ? 1 : 0, true;
  } else if (cn == "java/lang/reflect/Constructor") {
    JReflectFields* rf = (JReflectFields*)((JHeader*)ca[0].p() + 1);
    JMethod* m = (JMethod*)(uintptr_t)rf->ptr;
    if (mn == "newInstance")
      return out = JVal::ofRef(jvmReflectCtorNewInstance(ca[0].p(), ca[1].p())), true;
    if (mn == "getName") {
      JClass* oc = (JClass*)(uintptr_t)rf->owner;
      std::string dn = dottedClassName(oc->name);
      return out = JVal::ofRef(jvmNewString(dn.data(), dn.size())), true;
    }
    if (mn == "getParameterCount")
      return out = JVal::ofInt((int32_t)m->params.size()), true;
    if (mn == "setAccessible")
      return rf->accessible = ca[1].i() ? 1 : 0, true;
  } else if (cn == "java/lang/StackTraceElement") {
    if (mn == "<init>") {
      JStackTraceElemFields* f = (JStackTraceElemFields*)((JHeader*)ca[0].p() + 1);
      f->className = (JHeader*)ca[1].p();
      f->methodName = (JHeader*)ca[2].p();
      f->fileName = (JHeader*)ca[3].p();
      f->lineNumber = ca[4].i();
      return true;
    }
    JStackTraceElemFields* f = (JStackTraceElemFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "getClassName")
      return out = JVal::ofRef(f->className), true;
    if (mn == "getMethodName")
      return out = JVal::ofRef(f->methodName), true;
    if (mn == "getFileName")
      return out = JVal::ofRef(f->fileName), true;
    if (mn == "getLineNumber")
      return out = JVal::ofInt(f->lineNumber), true;
    if (mn == "toString") {
      std::string s = formatStackTraceElem(ca[0].p());
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
  } else if (cn == "java/lang/Thread") {
    if (mn == "<init>") {
      if (pRaw.empty())
        jvmThreadInit(ca[0].p(), nullptr, nullptr);
      else if (pRaw.size() == 1)
        if (md.find("String") != std::string::npos)
          jvmThreadInit(ca[0].p(), nullptr, ca[1].p());
        else
          jvmThreadInit(ca[0].p(), ca[1].p(), nullptr);
      else
        jvmThreadInit(ca[0].p(), ca[1].p(), ca[2].p());
      return true;
    }
    if (mn == "start")
      return jvmThreadStart(ca[0].p()), true;
    if (mn == "run")
      return jvmThreadRun(ca[0].p()), true;
    if (mn == "join")
      return jvmThreadJoin(ca[0].p(), pRaw.empty() ? 0 : ca[1].l()), true;
    if (mn == "sleep")
      return jvmThreadSleep(ca[0].l()), true;
    if (mn == "yield")
      return sched_yield(), true;
    if (mn == "currentThread")
      return out = JVal::ofRef(jvmThreadCurrent()), true;
    if (mn == "getName")
      return out = JVal::ofRef(threadBody(ca[0].p())->name), true;
    if (mn == "setName")
      return threadBody(ca[0].p())->name = (JHeader*)ca[1].p(), true;
    if (mn == "isAlive")
      return out = JVal::ofInt(threadBody(ca[0].p())->alive ? 1 : 0), true;
  } else if (cn == "java/lang/Enum") {
    if (mn == "equals")
      return out = JVal::ofInt(ca[0].p() == ca[1].p() ? 1 : 0), true;
  } else if (cn == "java/io/PrintStream") {
    if ((mn == "printf" || mn == "format") && pRaw.size() == 3)
      return out = JVal::ofRef(jvmPrintf(ca[0].p(), ca[2].p(), ca[3].p())), true;
  } else if (cn == "java/lang/Record") {
    if (mn == "<init>")
      return true;
  } else if (cn == "java/lang/String") {
    if (mn == "<init>") {
      if (pRaw.empty()) {
        jvmStrBoxSet(ca[0].p(), jvmNewString("", 0));
        return true;
      }
      if (pRaw[0] == '[') {
        JHeader* arr = (JHeader*)ca[1].p();
        if (!arr)
          jvmThrowNew("java/lang/NullPointerException", "");
        int32_t off = (pRaw.size() >= 3 && pRaw[1] == 'I') ? ca[2].i() : 0;
        int32_t len = (pRaw.size() >= 3 && pRaw[1] == 'I') ? ca[3].i() : arr->len;
        if (off < 0 || len < 0 || off + len > arr->len)
          jvmThrowNew("java/lang/StringIndexOutOfBoundsException", "String ctor");
        if (heapKind(arr) == 5) {
          const uint16_t* src = (const uint16_t*)(arr + 1) + off;
          std::string tmp((size_t)len, '\0');
          for (int32_t i = 0; i < len; i++)
            tmp[(size_t)i] = (char)src[i];
          jvmStrBoxSet(ca[0].p(), jvmNewString(tmp.data(), tmp.size()));
        } else {
          jvmStrBoxSet(ca[0].p(), jvmNewString((const char*)(arr + 1) + off, (size_t)len));
        }
        return true;
      }
      std::string s = objectToStdString(ca[1].p());
      jvmStrBoxSet(ca[0].p(), jvmNewString(s.data(), s.size()));
      return true;
    }
    if (mn == "getBytes")
      return out = JVal::ofRef(jvmStrGetBytes(ca[0].p())), true;
    if (mn == "join") {
      std::string d = objectToStdString(ca[0].p());
      std::string res;
      JHeader* elems = (JHeader*)ca[1].p();
      if (elems && heapKind(elems) == HK_REF_ARRAY) {
        JHeader** el = (JHeader**)(elems + 1);
        for (int32_t i = 0; i < elems->len; i++) {
          if (i)
            res += d;
          res += objectToStdString(el[i]);
        }
      } else if (elems) {
        void* itr = jvmListIterator(elems);
        bool first = true;
        while (jvmItrHasNext(itr)) {
          if (!first)
            res += d;
          first = false;
          res += objectToStdString(jvmItrNext(itr));
        }
      }
      return out = JVal::ofRef(jvmNewString(res.data(), res.size())), true;
    }
    if (mn == "matches") {
      void* p = jvmPatternCompile(ca[1].p(), 0);
      void* m = jvmPatternMatcher(p, ca[0].p());
      return out = JVal::ofInt(jvmMatcherMatches(m, true)), true;
    }
    if (mn == "replaceAll" || mn == "replaceFirst") {
      void* p = jvmPatternCompile(ca[1].p(), 0);
      void* m = jvmPatternMatcher(p, ca[0].p());
      return out = JVal::ofRef(jvmMatcherReplace(m, ca[2].p(), mn == "replaceAll")), true;
    }
  } else if (cn == "java/lang/Math" || cn == "java/lang/StrictMath") {
    if (mn == "sqrt")
      return out = JVal::ofDouble(sqrt(ca[0].d())), true;
    if (mn == "abs") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(ca[0].i() == INT32_MIN ? INT32_MIN : (ca[0].i() < 0 ? -ca[0].i() : ca[0].i())), true;
      if (pRaw[0] == 'J')
        return out = JVal::ofLong(ca[0].l() == INT64_MIN ? INT64_MIN : (ca[0].l() < 0 ? -ca[0].l() : ca[0].l())), true;
      if (pRaw[0] == 'F')
        return out = JVal::ofFloat(fabsf(ca[0].f())), true;
      return out = JVal::ofDouble(fabs(ca[0].d())), true;
    }
    if (mn == "min") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(std::min(ca[0].i(), ca[1].i())), true;
      if (pRaw[0] == 'J')
        return out = JVal::ofLong(std::min(ca[0].l(), ca[1].l())), true;
      if (pRaw[0] == 'F')
        return out = JVal::ofFloat(jvmMathMinF(ca[0].f(), ca[1].f())), true;
      return out = JVal::ofDouble(jvmMathMinD(ca[0].d(), ca[1].d())), true;
    }
    if (mn == "max") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(std::max(ca[0].i(), ca[1].i())), true;
      if (pRaw[0] == 'J')
        return out = JVal::ofLong(std::max(ca[0].l(), ca[1].l())), true;
      if (pRaw[0] == 'F')
        return out = JVal::ofFloat(jvmMathMaxF(ca[0].f(), ca[1].f())), true;
      return out = JVal::ofDouble(jvmMathMaxD(ca[0].d(), ca[1].d())), true;
    }
    if (mn == "floor")
      return out = JVal::ofDouble(floor(ca[0].d())), true;
    if (mn == "ceil")
      return out = JVal::ofDouble(ceil(ca[0].d())), true;
  } else if (cn == "java/util/LinkedList" || cn == "java/util/ArrayDeque" || cn == "java/util/Deque" || cn == "java/util/Queue") {
    if (mn == "<init>")
      return jvmDqInit(ca[0].p(), pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1].i() : 16), true;
    if (mn == "add") {
      if (pRaw.size() == 2)
        return jvmDqAddAt(ca[0].p(), ca[1].i(), ca[2].p()), true;
      if (((JHeader*)ca[0].p())->cls == rt.clsPriorityQueue)
        return out = JVal::ofInt(jvmPqOffer(ca[0].p(), ca[1].p())), true;
      return jvmDqAddLast(ca[0].p(), ca[1].p()), out = JVal::ofInt(1), true;
    }
    if (mn == "addFirst" || mn == "push")
      return jvmDqAddFirst(ca[0].p(), ca[1].p()), true;
    if (mn == "addLast")
      return jvmDqAddLast(ca[0].p(), ca[1].p()), true;
    if (mn == "offer" || mn == "offerLast") {
      if (((JHeader*)ca[0].p())->cls == rt.clsPriorityQueue)
        return out = JVal::ofInt(jvmPqOffer(ca[0].p(), ca[1].p())), true;
      return jvmDqAddLast(ca[0].p(), ca[1].p()), out = JVal::ofInt(1), true;
    }
    if (mn == "offerFirst")
      return jvmDqAddFirst(ca[0].p(), ca[1].p()), out = JVal::ofInt(1), true;
    if (mn == "removeFirst" || mn == "pop")
      return out = JVal::ofRef(jvmDqRemoveFirst(ca[0].p())), true;
    if (mn == "removeLast")
      return out = JVal::ofRef(jvmDqRemoveLast(ca[0].p())), true;
    if (mn == "poll" || mn == "pollFirst") {
      if (((JHeader*)ca[0].p())->cls == rt.clsPriorityQueue)
        return out = JVal::ofRef(jvmPqPoll(ca[0].p())), true;
      return out = JVal::ofRef(jvmDqPollFirst(ca[0].p())), true;
    }
    if (mn == "pollLast")
      return out = JVal::ofRef(jvmDqPollLast(ca[0].p())), true;
    if (mn == "peek" || mn == "peekFirst") {
      if (((JHeader*)ca[0].p())->cls == rt.clsPriorityQueue)
        return out = JVal::ofRef(jvmPqPeek(ca[0].p())), true;
      return out = JVal::ofRef(jvmDqPeekFirst(ca[0].p())), true;
    }
    if (mn == "peekLast")
      return out = JVal::ofRef(jvmDqPeekLast(ca[0].p())), true;
    if (mn == "getFirst") {
      if (dqBody(ca[0].p())->size == 0)
        jvmThrowNew("java/util/NoSuchElementException", "");
      return out = JVal::ofRef(jvmDqPeekFirst(ca[0].p())), true;
    }
    if (mn == "getLast") {
      if (dqBody(ca[0].p())->size == 0)
        jvmThrowNew("java/util/NoSuchElementException", "");
      return out = JVal::ofRef(jvmDqPeekLast(ca[0].p())), true;
    }
    if (mn == "get")
      return out = JVal::ofRef(jvmDqGet(ca[0].p(), ca[1].i())), true;
    if (mn == "set")
      return out = JVal::ofRef(jvmDqSet(ca[0].p(), ca[1].i(), ca[2].p())), true;
    if (mn == "remove") {
      if (pRaw.empty())
        return out = JVal::ofRef(jvmDqRemoveFirst(ca[0].p())), true;
      if (pRaw[0] == 'I')
        return out = JVal::ofRef(jvmDqRemoveAt(ca[0].p(), ca[1].i())), true;
      int32_t i = jvmDqIndexOf(ca[0].p(), ca[1].p());
      if (i < 0)
        return out = JVal::ofInt(0), true;
      jvmDqRemoveAt(ca[0].p(), i);
      return out = JVal::ofInt(1), true;
    }
    if (mn == "contains")
      return out = JVal::ofInt(jvmDqIndexOf(ca[0].p(), ca[1].p()) >= 0 ? 1 : 0), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmListSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmListSize(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "clear")
      return jvmListClear(ca[0].p()), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmListIterator(ca[0].p())), true;
  } else if (cn == "java/util/PriorityQueue") {
    if (mn == "<init>") {
      if (pRaw.empty())
        jvmPqInit(ca[0].p(), 11, nullptr);
      else if (pRaw.size() == 1 && pRaw[0] == 'I')
        jvmPqInit(ca[0].p(), ca[1].i(), nullptr);
      else if (pRaw.size() == 1)
        jvmPqInit(ca[0].p(), 11, ca[1].p());
      else
        jvmPqInit(ca[0].p(), ca[1].i(), ca[2].p());
      return true;
    }
    if (mn == "add" || mn == "offer")
      return out = JVal::ofInt(jvmPqOffer(ca[0].p(), ca[1].p())), true;
    if (mn == "poll")
      return out = JVal::ofRef(jvmPqPoll(ca[0].p())), true;
    if (mn == "remove" && pRaw.empty()) {
      if (pqBody(ca[0].p())->size == 0)
        jvmThrowNew("java/util/NoSuchElementException", "");
      return out = JVal::ofRef(jvmPqPoll(ca[0].p())), true;
    }
    if (mn == "peek")
      return out = JVal::ofRef(jvmPqPeek(ca[0].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(pqBody(ca[0].p())->size), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(pqBody(ca[0].p())->size == 0 ? 1 : 0), true;
    if (mn == "clear")
      return pqBody(ca[0].p())->size = 0, true;
    if (mn == "contains")
      return out = JVal::ofInt(jvmListContains(ca[0].p(), ca[1].p())), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmListIterator(ca[0].p())), true;
  } else if (cn == "java/util/TreeMap") {
    if (mn == "<init>") {
      JTreeMapFields* b = tmBody(ca[0].p());
      b->root = nullptr;
      b->comparator = pRaw.size() == 1 ? (JHeader*)ca[1].p() : nullptr;
      b->size = 0;
      return true;
    }
    if (mn == "put")
      return out = JVal::ofRef(jvmTmPut(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "get") {
      JHeader* n = tmFindNode(ca[0].p(), ca[1].p());
      return out = JVal::ofRef(n ? (void*)tnBody(n)->val : nullptr), true;
    }
    if (mn == "getOrDefault") {
      JHeader* n = tmFindNode(ca[0].p(), ca[1].p());
      return out = JVal::ofRef(n ? (void*)tnBody(n)->val : ca[2].p()), true;
    }
    if (mn == "firstKey")
      return out = JVal::ofRef(jvmTmFirstKey(ca[0].p())), true;
    if (mn == "lastKey")
      return out = JVal::ofRef(jvmTmLastKey(ca[0].p())), true;
    if (mn == "containsKey")
      return out = JVal::ofInt(tmFindNode(ca[0].p(), ca[1].p()) ? 1 : 0), true;
    if (mn == "remove")
      return out = JVal::ofRef(jvmTmRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(tmBody(ca[0].p())->size), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(tmBody(ca[0].p())->size == 0 ? 1 : 0), true;
    if (mn == "clear")
      return tmBody(ca[0].p())->root = nullptr, tmBody(ca[0].p())->size = 0, true;
    if (mn == "keySet")
      return out = JVal::ofRef(jvmTmExtractList(ca[0].p(), false)), true;
    if (mn == "values")
      return out = JVal::ofRef(jvmTmExtractList(ca[0].p(), true)), true;
  } else if (cn == "java/util/Collections") {
    if (mn == "sort")
      return jvmCollectionsSort(ca[0].p(), pRaw.size() >= 2 ? ca[1].p() : nullptr), true;
    if (mn == "reverse")
      return jvmCollectionsReverse(ca[0].p()), true;
    if (mn == "min")
      return out = JVal::ofRef(jvmCollectionsMinMax(ca[0].p(), pRaw.size() >= 2 ? ca[1].p() : nullptr, false)), true;
    if (mn == "max")
      return out = JVal::ofRef(jvmCollectionsMinMax(ca[0].p(), pRaw.size() >= 2 ? ca[1].p() : nullptr, true)), true;
    if (mn == "emptyList") {
      JHeader* al = jvmNewObjRaw(rt.clsArrayList);
      jvmAlInit(al, 0);
      JHeader* ul = jvmNewObjRaw(rt.clsUnmodList);
      memcpy(ul + 1, &al, sizeof(al));
      return out = JVal::ofRef(ul), true;
    }
    if (mn == "singletonList") {
      JHeader* al = jvmNewObjRaw(rt.clsArrayList);
      jvmAlInit(al, 1);
      jvmAlAdd(al, ca[0].p());
      JHeader* ul = jvmNewObjRaw(rt.clsUnmodList);
      memcpy(ul + 1, &al, sizeof(al));
      return out = JVal::ofRef(ul), true;
    }
    if (mn == "unmodifiableList") {
      if (!ca[0].p())
        jvmThrowNew("java/lang/NullPointerException", "");
      JHeader* ul = jvmNewObjRaw(rt.clsUnmodList);
      void* inner = ca[0].p();
      memcpy(ul + 1, &inner, sizeof(inner));
      return out = JVal::ofRef(ul), true;
    }
  } else if (cn == "java/util/Objects") {
    if (mn == "equals") {
      if (ca[0].p() == ca[1].p())
        return out = JVal::ofInt(1), true;
      if (!ca[0].p() || !ca[1].p())
        return out = JVal::ofInt(0), true;
      return out = JVal::ofInt(jvmObjectEquals(ca[0].p(), ca[1].p())), true;
    }
    if (mn == "hashCode")
      return out = JVal::ofInt(ca[0].p() ? jvmObjectHashCode(ca[0].p()) : 0), true;
    if (mn == "hash") {
      JHeader* arr = (JHeader*)ca[0].p();
      if (!arr)
        return out = JVal::ofInt(0), true;
      int32_t h = 1;
      void** el = (void**)(arr + 1);
      for (int32_t i = 0; i < arr->len; i++)
        h = h * 31 + (el[i] ? jvmObjectHashCode(el[i]) : 0);
      return out = JVal::ofInt(h), true;
    }
    if (mn == "requireNonNull") {
      if (!ca[0].p())
        jvmThrowNew("java/lang/NullPointerException", pRaw.size() >= 2 && ca[1].p() ? objectToStdString(ca[1].p()) : "");
      return out = ca[0], true;
    }
    if (mn == "toString") {
      if (pRaw.size() >= 2 && !ca[0].p())
        return out = ca[1], true;
      return out = JVal::ofRef(jvmObjectToString(ca[0].p())), true;
    }
    if (mn == "isNull")
      return out = JVal::ofInt(ca[0].p() ? 0 : 1), true;
    if (mn == "nonNull")
      return out = JVal::ofInt(ca[0].p() ? 1 : 0), true;
  } else if (cn == "java/util/Optional") {
    if (mn == "of") {
      if (!ca[0].p())
        jvmThrowNew("java/lang/NullPointerException", "");
      JHeader* o = jvmNewObjRaw(rt.clsOptional);
      void* v = ca[0].p();
      memcpy(o + 1, &v, sizeof(v));
      return out = JVal::ofRef(o), true;
    }
    if (mn == "ofNullable") {
      JHeader* o = jvmNewObjRaw(rt.clsOptional);
      void* v = ca[0].p();
      memcpy(o + 1, &v, sizeof(v));
      return out = JVal::ofRef(o), true;
    }
    if (mn == "empty")
      return out = JVal::ofRef(jvmNewObjRaw(rt.clsOptional)), true;
    void* val = nullptr;
    memcpy(&val, (JHeader*)ca[0].p() + 1, sizeof(val));
    if (mn == "isPresent")
      return out = JVal::ofInt(val ? 1 : 0), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(val ? 0 : 1), true;
    if (mn == "get") {
      if (!val)
        jvmThrowNew("java/util/NoSuchElementException", "No value present");
      return out = JVal::ofRef(val), true;
    }
    if (mn == "orElse")
      return out = JVal::ofRef(val ? val : ca[1].p()), true;
    if (mn == "orElseGet") {
      if (val)
        return out = JVal::ofRef(val), true;
      uint64_t a0 = (uint64_t)(uintptr_t)ca[1].p();
      return out = JVal::ofRef((void*)(uintptr_t)jvmInvokeVirtualRaw(ca[1].p(), "get", "()Ljava/lang/Object;", &a0, 1)), true;
    }
    if (mn == "map") {
      if (!val)
        return out = JVal::ofRef(jvmNewObjRaw(rt.clsOptional)), true;
      uint64_t a[2] = {(uint64_t)(uintptr_t)ca[1].p(), (uint64_t)(uintptr_t)val};
      void* res = (void*)(uintptr_t)jvmInvokeVirtualRaw(ca[1].p(), "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", a, 2);
      JHeader* o = jvmNewObjRaw(rt.clsOptional);
      memcpy(o + 1, &res, sizeof(res));
      return out = JVal::ofRef(o), true;
    }
  } else if (cn == "java/util/StringTokenizer") {
    JStrTokFields* st = (JStrTokFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>") {
      st->str = (JHeader*)ca[1].p();
      st->delim = pRaw.size() >= 2 ? (JHeader*)ca[2].p() : jvmNewString(" \t\n\r\f", 5);
      st->retDelims = pRaw.size() >= 3 ? (ca[3].i() ? 1 : 0) : 0;
      st->pos = 0;
      return true;
    }
    if (mn == "hasMoreTokens" || mn == "hasMoreElements") {
      int32_t np = stSkipDelims(st, st->pos);
      return out = JVal::ofInt(st->str && np < st->str->len ? 1 : 0), true;
    }
    if (mn == "nextToken" || mn == "nextElement") {
      if (pRaw.size() == 1)
        st->delim = (JHeader*)ca[1].p();
      int32_t start = stSkipDelims(st, st->pos);
      if (!st->str || start >= st->str->len)
        jvmThrowNew("java/util/NoSuchElementException", "");
      int32_t end = stScanToken(st, start);
      st->pos = end;
      return out = JVal::ofRef(jvmNewString(jstrData(st->str) + start, (size_t)(end - start))), true;
    }
    if (mn == "countTokens") {
      int32_t cnt = 0, p = st->pos;
      while (st->str && p < st->str->len) {
        p = stSkipDelims(st, p);
        if (p >= st->str->len)
          break;
        p = stScanToken(st, p);
        cnt++;
      }
      return out = JVal::ofInt(cnt), true;
    }
  } else if (cn == "java/math/BigInteger") {
    if (mn == "<init>") {
      jvmBigIntInitStr(ca[0].p(), ca[1].p(), pRaw.size() >= 2 ? ca[2].i() : 10);
      return true;
    }
    if (mn == "signum")
      return out = JVal::ofInt(biBody(ca[0].p())->sign), true;
    if (mn == "intValue")
      return out = JVal::ofInt((int32_t)jvmBigIntLongValue(ca[0].p())), true;
    if (mn == "toString") {
      std::string s = jvmBigIntToStdString(ca[0].p(), pRaw.size() == 1 ? ca[1].i() : 10);
      return out = JVal::ofRef(jvmNewString(s.data(), s.size())), true;
    }
  } else if (cn == "java/util/regex/Pattern") {
    if (mn == "compile")
      return out = JVal::ofRef(jvmPatternCompile(ca[0].p(), pRaw.size() >= 2 ? ca[1].i() : 0)), true;
    if (mn == "matcher")
      return out = JVal::ofRef(jvmPatternMatcher(ca[0].p(), ca[1].p())), true;
    if (mn == "matches") {
      void* p = jvmPatternCompile(ca[0].p(), 0);
      void* m = jvmPatternMatcher(p, ca[1].p());
      return out = JVal::ofInt(jvmMatcherMatches(m, true)), true;
    }
    if (mn == "pattern")
      return out = JVal::ofRef(((JPatternFields*)((JHeader*)ca[0].p() + 1))->regex), true;
  } else if (cn == "java/util/regex/Matcher") {
    if (mn == "find")
      return out = JVal::ofInt(jvmMatcherFind(ca[0].p(), pRaw.size() == 1 ? ca[1].i() : -1)), true;
    if (mn == "matches")
      return out = JVal::ofInt(jvmMatcherMatches(ca[0].p(), true)), true;
    if (mn == "lookingAt")
      return out = JVal::ofInt(jvmMatcherMatches(ca[0].p(), false)), true;
    if (mn == "group")
      return out = JVal::ofRef(jvmMatcherGroup(ca[0].p(), pRaw.size() == 1 ? ca[1].i() : 0)), true;
    if (mn == "groupCount") {
      JMatcherFields* mf = (JMatcherFields*)((JHeader*)ca[0].p() + 1);
      return out = JVal::ofInt(getPatternProg(mf->pattern).numGroups), true;
    }
    if (mn == "start" || mn == "end") {
      JMatcherFields* mf = (JMatcherFields*)((JHeader*)ca[0].p() + 1);
      if (!mf->matched)
        jvmThrowNew("java/lang/IllegalStateException", "No match found");
      int32_t g = pRaw.size() == 1 ? ca[1].i() : 0;
      JHeader* arr = mn == "start" ? mf->starts : mf->ends;
      if (!arr || g < 0 || g >= arr->len)
        jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(g));
      return out = JVal::ofInt(((int32_t*)(arr + 1))[g]), true;
    }
    if (mn == "replaceAll")
      return out = JVal::ofRef(jvmMatcherReplace(ca[0].p(), ca[1].p(), true)), true;
    if (mn == "replaceFirst")
      return out = JVal::ofRef(jvmMatcherReplace(ca[0].p(), ca[1].p(), false)), true;
    if (mn == "reset") {
      JMatcherFields* mf = (JMatcherFields*)((JHeader*)ca[0].p() + 1);
      if (pRaw.size() == 1) {
        std::string s = objectToStdString(ca[1].p());
        mf->input = jvmNewString(s.data(), s.size());
      }
      mf->searchPos = 0;
      mf->matched = 0;
      return out = ca[0], true;
    }
  } else if (cn == "java/io/File") {
    if (mn == "<init>") {
      std::string p;
      if (pRaw.size() == 1)
        p = jstrToStd(ca[1].p());
      else {
        std::string base = ((JHeader*)ca[1].p())->cls == rt.clsFile ? fileObjPath(ca[1].p()) : jstrToStd(ca[1].p());
        std::string child = jstrToStd(ca[2].p());
        p = base.empty() ? child : (base + "/" + child);
      }
      JHeader* ps = jvmNewString(p.data(), p.size());
      memcpy((JHeader*)ca[0].p() + 1, &ps, sizeof(ps));
      return true;
    }
    std::string p = fileObjPath(ca[0].p());
    if (mn == "exists") {
      struct stat st;
      return out = JVal::ofInt(stat(p.c_str(), &st) == 0 ? 1 : 0), true;
    }
    if (mn == "length") {
      struct stat st;
      return out = JVal::ofLong(stat(p.c_str(), &st) == 0 ? (int64_t)st.st_size : 0), true;
    }
    if (mn == "delete")
      return out = JVal::ofInt(unlink(p.c_str()) == 0 || rmdir(p.c_str()) == 0 ? 1 : 0), true;
    if (mn == "getPath" || mn == "toString")
      return out = JVal::ofRef(jvmNewString(p.data(), p.size())), true;
    if (mn == "getName") {
      size_t sl = p.find_last_of('/');
      std::string nm = sl == std::string::npos ? p : p.substr(sl + 1);
      return out = JVal::ofRef(jvmNewString(nm.data(), nm.size())), true;
    }
    if (mn == "isFile") {
      struct stat st;
      return out = JVal::ofInt(stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) ? 1 : 0), true;
    }
    if (mn == "isDirectory") {
      struct stat st;
      return out = JVal::ofInt(stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode) ? 1 : 0), true;
    }
    if (mn == "mkdir")
      return out = JVal::ofInt(mkdir(p.c_str(), 0755) == 0 ? 1 : 0), true;
    if (mn == "toPath")
      return out = JVal::ofRef(makePathObj(p)), true;
  } else if (cn == "java/io/FileInputStream") {
    if (mn == "<init>") {
      std::string p = ((JHeader*)ca[1].p())->cls == rt.clsFile ? fileObjPath(ca[1].p()) : jstrToStd(ca[1].p());
      FILE* fp = fopen(p.c_str(), "rb");
      if (!fp)
        jvmThrowNew("java/io/FileNotFoundException", p);
      fpField(ca[0].p()) = fp;
      return true;
    }
    if (mn == "read") {
      if (pRaw.empty())
        return out = JVal::ofInt(jvmStreamReadByte(ca[0].p())), true;
      if (pRaw.size() == 1)
        return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), 0, ((JHeader*)ca[1].p())->len)), true;
      return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), ca[2].i(), ca[3].i())), true;
    }
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/FileOutputStream") {
    if (mn == "<init>") {
      std::string p = ((JHeader*)ca[1].p())->cls == rt.clsFile ? fileObjPath(ca[1].p()) : jstrToStd(ca[1].p());
      bool app = pRaw.size() >= 2 && pRaw[1] == 'Z' && ca[2].i() != 0;
      FILE* fp = fopen(p.c_str(), app ? "ab" : "wb");
      if (!fp)
        jvmThrowNew("java/io/FileNotFoundException", p);
      fpField(ca[0].p()) = fp;
      return true;
    }
    if (mn == "write") {
      if (pRaw[0] == 'I') {
        uint8_t b = (uint8_t)ca[1].i();
        jvmStreamWriteBytes(ca[0].p(), &b, 1);
      } else if (pRaw.size() == 1) {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1), (size_t)arr->len);
      } else {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1) + ca[2].i(), (size_t)ca[3].i());
      }
      return true;
    }
    if (mn == "flush")
      return jvmStreamFlush(ca[0].p()), true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/ByteArrayInputStream") {
    JByteArrInFields* b = (JByteArrInFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>") {
      JHeader* arr = (JHeader*)ca[1].p();
      if (!arr)
        jvmThrowNew("java/lang/NullPointerException", "");
      b->buf = arr;
      b->pos = pRaw.size() >= 2 ? ca[2].i() : 0;
      b->count = pRaw.size() >= 3 ? std::min(arr->len, b->pos + ca[3].i()) : arr->len;
      return true;
    }
    if (mn == "read") {
      if (pRaw.empty())
        return out = JVal::ofInt(jvmStreamReadByte(ca[0].p())), true;
      if (pRaw.size() == 1)
        return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), 0, ((JHeader*)ca[1].p())->len)), true;
      return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), ca[2].i(), ca[3].i())), true;
    }
    if (mn == "available")
      return out = JVal::ofInt(std::max(0, b->count - b->pos)), true;
    if (mn == "reset")
      return b->pos = 0, true;
    if (mn == "close")
      return true;
  } else if (cn == "java/io/ByteArrayOutputStream") {
    JByteArrOutFields* b = (JByteArrOutFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>") {
      int32_t cap = pRaw.size() == 1 ? ca[1].i() : 32;
      b->buf = (JHeader*)jvmNewArray(8, std::max(cap, 16));
      b->count = 0;
      return true;
    }
    if (mn == "write") {
      if (pRaw[0] == 'I') {
        uint8_t byte = (uint8_t)ca[1].i();
        jvmStreamWriteBytes(ca[0].p(), &byte, 1);
      } else if (pRaw.size() == 1) {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1), (size_t)arr->len);
      } else {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1) + ca[2].i(), (size_t)ca[3].i());
      }
      return true;
    }
    if (mn == "toByteArray") {
      JHeader* res = (JHeader*)jvmNewArray(8, b->count);
      if (b->buf && b->count > 0)
        memcpy(res + 1, b->buf + 1, (size_t)b->count);
      return out = JVal::ofRef(res), true;
    }
    if (mn == "toString")
      return out = JVal::ofRef(b->buf && b->count > 0 ? jvmNewString((const char*)(b->buf + 1), (size_t)b->count) : jvmNewString("", 0)), true;
    if (mn == "size")
      return out = JVal::ofInt(b->count), true;
    if (mn == "reset")
      return b->count = 0, true;
    if (mn == "flush" || mn == "close")
      return true;
  } else if (cn == "java/io/InputStream") {
    if (mn == "read") {
      if (pRaw.empty())
        return out = JVal::ofInt(jvmStreamReadByte(ca[0].p())), true;
      if (pRaw.size() == 1)
        return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), 0, ((JHeader*)ca[1].p())->len)), true;
      return out = JVal::ofInt(jvmStreamReadBuf(ca[0].p(), ca[1].p(), ca[2].i(), ca[3].i())), true;
    }
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/OutputStream") {
    if (mn == "write") {
      if (pRaw[0] == 'I') {
        uint8_t byte = (uint8_t)ca[1].i();
        jvmStreamWriteBytes(ca[0].p(), &byte, 1);
      } else if (pRaw.size() == 1) {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1), (size_t)arr->len);
      } else {
        JHeader* arr = (JHeader*)ca[1].p();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)(arr + 1) + ca[2].i(), (size_t)ca[3].i());
      }
      return true;
    }
    if (mn == "flush")
      return jvmStreamFlush(ca[0].p()), true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/InputStreamReader") {
    if (mn == "<init>") {
      void* in = ca[1].p();
      memcpy((JHeader*)ca[0].p() + 1, &in, sizeof(in));
      return true;
    }
    if (mn == "read")
      return out = JVal::ofInt(jvmReaderReadChar(ca[0].p())), true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/FileReader") {
    if (mn == "<init>") {
      std::string p = ((JHeader*)ca[1].p())->cls == rt.clsFile ? fileObjPath(ca[1].p()) : jstrToStd(ca[1].p());
      FILE* fp = fopen(p.c_str(), "rb");
      if (!fp)
        jvmThrowNew("java/io/FileNotFoundException", p);
      JHeader* fis = jvmNewObjRaw(rt.clsFileInputStream);
      fpField(fis) = fp;
      memcpy((JHeader*)ca[0].p() + 1, &fis, sizeof(fis));
      return true;
    }
    if (mn == "read")
      return out = JVal::ofInt(jvmReaderReadChar(ca[0].p())), true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/BufferedReader" || cn == "java/io/Reader") {
    if (mn == "<init>") {
      void* in = ca[1].p();
      memcpy((JHeader*)ca[0].p() + 1, &in, sizeof(in));
      return true;
    }
    if (mn == "readLine")
      return out = JVal::ofRef(jvmBufferedReaderReadLine(ca[0].p())), true;
    if (mn == "read") {
      if (pRaw.empty())
        return out = JVal::ofInt(jvmReaderReadChar(ca[0].p())), true;
      JHeader* arr = (JHeader*)ca[1].p();
      int32_t off = pRaw.size() >= 3 ? ca[2].i() : 0;
      int32_t len = pRaw.size() >= 3 ? ca[3].i() : arr->len;
      uint16_t* dst = (uint16_t*)(arr + 1) + off;
      int32_t n = 0;
      for (; n < len; n++) {
        int32_t c = jvmReaderReadChar(ca[0].p());
        if (c < 0)
          break;
        dst[n] = (uint16_t)c;
      }
      return out = JVal::ofInt(n == 0 && len > 0 ? -1 : n), true;
    }
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/FileWriter" || cn == "java/io/Writer") {
    if (mn == "<init>") {
      std::string p = ((JHeader*)ca[1].p())->cls == rt.clsFile ? fileObjPath(ca[1].p()) : jstrToStd(ca[1].p());
      bool app = pRaw.size() >= 2 && pRaw[1] == 'Z' && ca[2].i() != 0;
      FILE* fp = fopen(p.c_str(), app ? "ab" : "wb");
      if (!fp)
        jvmThrowNew("java/io/IOException", "Cannot open " + p);
      fpField(ca[0].p()) = fp;
      return true;
    }
    if (mn == "write") {
      if (pRaw[0] == 'I') {
        uint8_t b = (uint8_t)ca[1].i();
        jvmStreamWriteBytes(ca[0].p(), &b, 1);
      } else if (pRaw[0] == 'L') {
        std::string s = jstrToStd(ca[1].p());
        size_t off = pRaw.size() >= 3 ? (size_t)ca[2].i() : 0;
        size_t len = pRaw.size() >= 3 ? (size_t)ca[3].i() : s.size();
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)s.data() + off, len);
      } else if (pRaw[0] == '[') {
        JHeader* arr = (JHeader*)ca[1].p();
        int32_t off = pRaw.size() >= 3 ? ca[2].i() : 0;
        int32_t len = pRaw.size() >= 3 ? ca[3].i() : arr->len;
        const uint16_t* src = (const uint16_t*)(arr + 1) + off;
        std::string tmp((size_t)len, '\0');
        for (int32_t i = 0; i < len; i++)
          tmp[(size_t)i] = (char)src[i];
        jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)tmp.data(), tmp.size());
      }
      return true;
    }
    if (mn == "flush")
      return jvmStreamFlush(ca[0].p()), true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/io/PrintWriter") {
    JPrintWriterFields* pw = (JPrintWriterFields*)((JHeader*)ca[0].p() + 1);
    if (mn == "<init>") {
      JHeader* arg = (JHeader*)ca[1].p();
      if (!arg)
        jvmThrowNew("java/lang/NullPointerException", "");
      if (heapKind(arg) == HK_STRING || arg->cls == rt.clsFile) {
        std::string p = arg->cls == rt.clsFile ? fileObjPath(arg) : jstrToStd(arg);
        FILE* fp = fopen(p.c_str(), "wb");
        if (!fp)
          jvmThrowNew("java/io/FileNotFoundException", p);
        pw->out = nullptr;
        pw->fp = (int64_t)(uintptr_t)fp;
        pw->ownsFp = 1;
      } else {
        pw->out = arg;
        pw->fp = 0;
        pw->ownsFp = 0;
      }
      return true;
    }
    auto pwEmit = [&](const std::string& s) {
      jvmStreamWriteBytes(ca[0].p(), (const uint8_t*)s.data(), s.size());
    };
    if (mn == "print" || mn == "println") {
      std::string s;
      if (!pRaw.empty()) {
        char r = pRaw[0];
        if (r == 'Z')
          s = ca[1].i() ? "true" : "false";
        else if (r == 'C')
          s.push_back((char)ca[1].i());
        else if (r == 'I' || r == 'B' || r == 'S')
          s = std::to_string(ca[1].i());
        else if (r == 'J')
          s = std::to_string((long long)ca[1].l());
        else if (r == 'F')
          s = javaFloatToString(ca[1].f());
        else if (r == 'D')
          s = javaDoubleToString(ca[1].d());
        else
          s = objectToStdString(ca[1].p());
      }
      if (mn == "println")
        s.push_back('\n');
      pwEmit(s);
      return true;
    }
    if (mn == "printf" || mn == "format") {
      JHeader* fh = (JHeader*)(pRaw.size() == 3 ? ca[2].p() : ca[1].p());
      JHeader* aa = (JHeader*)(pRaw.size() == 3 ? ca[3].p() : ca[2].p());
      pwEmit(javaFormat(jstrData(fh), (size_t)fh->len, aa));
      return out = ca[0], true;
    }
    if (mn == "write") {
      if (pRaw[0] == 'I') {
        uint8_t b = (uint8_t)ca[1].i();
        jvmStreamWriteBytes(ca[0].p(), &b, 1);
      } else {
        pwEmit(jstrToStd(ca[1].p()));
      }
      return true;
    }
    if (mn == "flush")
      return jvmStreamFlush(ca[0].p()), true;
    if (mn == "close")
      return jvmStreamClose(ca[0].p()), true;
  } else if (cn == "java/lang/System") {
    if (mn == "exit")
      exit(ca[0].i());
  } else if (cn == "java/lang/Integer") {
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxInt(jvmParseInt(ca[0].p()))), true;
    if (mn == "toString")
      return out = JVal::ofRef(jvmStrValI(jvmUnboxInt(ca[0].p()))), true;
    if (mn == "compare")
      return out = JVal::ofInt(ca[0].i() < ca[1].i() ? -1 : (ca[0].i() > ca[1].i() ? 1 : 0)), true;
  } else if (cn == "java/lang/Long") {
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxLong(jvmParseLong(ca[0].p()))), true;
    if (mn == "toString")
      return out = JVal::ofRef(jvmStrValL(jvmUnboxLong(ca[0].p()))), true;
    if (mn == "compare")
      return out = JVal::ofInt(ca[0].l() < ca[1].l() ? -1 : (ca[0].l() > ca[1].l() ? 1 : 0)), true;
  } else if (cn == "java/lang/Double") {
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxDouble(jvmParseDouble(ca[0].p()))), true;
    if (mn == "toString")
      return out = JVal::ofRef(jvmStrValD(jvmUnboxDouble(ca[0].p()))), true;
    if (mn == "isNaN")
      return out = JVal::ofInt(std::isnan(ca[0].d()) ? 1 : 0), true;
    if (mn == "doubleToLongBits" || mn == "doubleToRawLongBits")
      return out = JVal::ofLong((int64_t)ca[0].u), true;
    if (mn == "longBitsToDouble")
      return out = JVal{ca[0].u, JT_DOUBLE}, true;
  } else if (JClass* tc = rt.resolveClass(cn); tc && tc->isBuiltin && rt.isAssignableFrom(rt.clsThrowable, tc)) {
    if (mn == "<init>") {
      void* msg = nullptr;
      void* cause = nullptr;
      if (pRaw.size() == 1 && pRaw[0] == 'L') {
        if (md.find("Throwable") != std::string::npos)
          cause = ca[1].p();
        else
          msg = ca[1].p();
      } else if (pRaw.size() >= 2) {
        msg = ca[1].p();
        cause = ca[2].p();
      }
      jvmThrowableInit(ca[0].p(), msg, cause, nullptr, nullptr, 0);
      return true;
    }
    if (mn == "getMessage") {
      JHeader* msg = nullptr;
      memcpy(&msg, (uint8_t*)ca[0].p() + rt.clsThrowable->fields[0].offset, sizeof(msg));
      return out = JVal::ofRef(msg), true;
    }
    if (mn == "getCause") {
      JHeader* cause = nullptr;
      memcpy(&cause, (uint8_t*)ca[0].p() + rt.clsThrowable->fields[2].offset, sizeof(cause));
      return out = JVal::ofRef(cause), true;
    }
    if (mn == "getStackTrace")
      return out = JVal::ofRef(jvmThrowableGetStackTrace(ca[0].p())), true;
    if (mn == "addSuppressed")
      return jvmThrowableAddSuppressed(ca[0].p(), ca[1].p()), true;
    if (mn == "getSuppressed")
      return out = JVal::ofRef(jvmThrowableGetSuppressed(ca[0].p())), true;
    if (mn == "printStackTrace") {
      jvmThrowablePrintStackTrace(ca[0].p(), pRaw.empty() ? stderr : psStream(ca[1].p()));
      return true;
    }
    if (mn == "fillInStackTrace") {
      jvmFillInStackTrace((JHeader*)ca[0].p());
      return out = ca[0], true;
    }
    if (mn == "toString")
      return out = JVal::ofRef(jvmObjectToString(ca[0].p())), true;
  }
  (void)md;
  return false;
}

static uint16_t rdU2(const uint8_t* c, size_t p) { return (uint16_t)((c[p] << 8) | c[p + 1]); }
static int16_t rdS2(const uint8_t* c, size_t p) { return (int16_t)rdU2(c, p); }
static int32_t rdS4(const uint8_t* c, size_t p) {
  return (int32_t)(((uint32_t)c[p] << 24) | ((uint32_t)c[p + 1] << 16) | ((uint32_t)c[p + 2] << 8) | c[p + 3]);
}
static int32_t f2iJava(double v) {
  return std::isnan(v) ? 0 : v >= (double)INT32_MAX ? INT32_MAX
                         : v <= (double)INT32_MIN   ? INT32_MIN
                                                    : (int32_t)v;
}
static int64_t f2lJava(double v) {
  return std::isnan(v) ? 0 : v >= 9223372036854775808.0 ? INT64_MAX
                         : v <= -9223372036854775808.0  ? INT64_MIN
                                                        : (int64_t)v;
}

// --- JVM Bytecode Interpreter ---

static JVal interpret(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args) {
  std::vector<JVal> loc(std::max<size_t>(m.maxLocals + 2, 8)), stk;
  stk.reserve(m.maxStack + 4);
  for (size_t s = 0, i = 0; i < args.size(); i++) {
    loc[s] = args[i];
    s += isCat2(args[i].ty) ? 2 : 1;
  }

  volatile size_t pc = 0;
  InterpFrame iframe{&loc, &stk, &cls, &m, &pc, gInterpTop};
  gInterpTop = &iframe;
  struct PopInterp {
    ~PopInterp() { gInterpTop = gInterpTop->prev; }
  } popInterp;

  void* volatile syncObj = nullptr;
  if (m.isSynchronized) {
    syncObj = m.isStatic ? (void*)jvmClassObj(&cls) : args[0].p();
    jvmSyncEnter(syncObj);
  }
  struct SyncGuard {
    void* volatile* objPtr;
    ~SyncGuard() {
      if (*objPtr)
        jvmSyncExit(*objPtr);
    }
  } syncGuard{&syncObj};

  ExcFrame* prevExc = gExcTop;
  std::unique_ptr<ExcFrame> eframe;
  bool hasEx = !m.exHandlers.empty();
  if (hasEx) {
    eframe = std::make_unique<ExcFrame>();
    eframe->prev = prevExc;
    eframe->savedInterp = &iframe;
    eframe->savedSyncDepth = gSyncStack.size();
    gExcTop = eframe.get();
  }
  struct ExcRestore {
    ExcFrame* saved;
    ~ExcRestore() { gExcTop = saved; }
  } excRestore{prevExc};

  if (hasEx && setjmp(eframe->jb) != 0) {
    JHeader* exc = gPendingExc;
    bool caught = false;
    for (const JExceptionHandler& eh : m.exHandlers) {
      if (pc >= eh.startPc && pc < eh.endPc) {
        if (eh.catchType == 0) {
          caught = true;
          pc = eh.handlerPc;
          break;
        }
        JClass* catchCls = rt.resolveClass(cls.className(eh.catchType));
        if (catchCls && exc && rt.isAssignableFrom(catchCls, exc->cls)) {
          caught = true;
          pc = eh.handlerPc;
          break;
        }
      }
    }
    if (!caught) {
      gExcTop = prevExc;
      jvmThrowObj(exc);
    }
    gPendingExc = nullptr;
    stk.clear();
    stk.push_back(JVal::ofRef(exc));
  }

  auto push = [&](JVal v) { stk.push_back(v); };
  auto pop = [&]() {
    JVal v = stk.back();
    stk.pop_back();
    return v;
  };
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
      push(JVal::ofRef(jvmInternString(cls.utf8((uint16_t)e.u1))));
    else if (e.tag == CP_Class)
      push(JVal::ofRef(jvmClassObj(rt.resolveClass(cls.utf8((uint16_t)e.u1)))));
  };

  const uint8_t* code = m.code.data();
  for (size_t len = m.code.size(); pc < len;) {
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
    } else if (op >= 0x57 && op <= 0x5f) {
      applyStackOp(op, stk, [](const JVal& v) { return isCat2(v.ty); });
      pc++;
    } else if (op == 0x84) {
      loc[code[pc + 1]] = JVal::ofInt((int32_t)((uint32_t)loc[code[pc + 1]].i() + (uint32_t)(int32_t)(int8_t)code[pc + 2]));
      pc += 3;
    } else if (op == 0xc4) {
      uint8_t sub = code[pc + 1];
      uint16_t idx = rdU2(code, pc + 2);
      if (sub == 0x84) {
        int16_t d = rdS2(code, pc + 4);
        loc[idx] = JVal::ofInt((int32_t)((uint32_t)loc[idx].i() + (uint32_t)(int32_t)d));
        pc += 6;
      } else if (sub >= 0x15 && sub <= 0x19) {
        push(loc[idx]);
        pc += 4;
      } else if (sub >= 0x36 && sub <= 0x3a) {
        loc[idx] = pop();
        pc += 4;
      } else {
        fprintf(stderr, "jvm: unsupported wide sub-opcode 0x%02x\n", sub);
        exit(1);
      }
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
        push(JVal::ofRef(gSystemOut));
      else if (op == 0xb2 && cn == "java/lang/System" && fn == "err")
        push(JVal::ofRef(gSystemErr));
      else if (op == 0xb2 && cn == "java/lang/System" && fn == "in")
        push(JVal::ofRef(gSystemIn));
      else {
        JClass* tc = rt.resolveClass(cn);
        JClass* owner = nullptr;
        JField* jf = rt.findField(tc, fn, &owner);
        if (!owner || !jf) {
          fprintf(stderr, "jvm: unresolved static field %s.%s\n", cn.c_str(), fn.c_str());
          exit(1);
        }
        jvmEnsureClinit(rt, owner);
        if (op == 0xb2)
          push(JVal{owner->statics[jf->offset], jf->ty});
        else
          owner->statics[jf->offset] = pop().u;
      }
      pc += 3;
    } else if (op == 0xb4 || op == 0xb5) {
      std::string cn, fn, fd;
      cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
      JClass* tc = rt.resolveClass(cn);
      JField* jf = rt.findField(tc, fn);
      if (!tc || !jf) {
        fprintf(stderr, "jvm: unresolved field %s.%s\n", cn.c_str(), fn.c_str());
        exit(1);
      }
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
    } else if (op >= 0xb6 && op <= 0xb9) {
      std::string cn, mn, md;
      cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
      std::vector<JType> pty;
      std::vector<char> pRaw;
      JType rty = JT_VOID;
      parseMethodDesc(md, pty, rty, &pRaw);
      if (op == 0xb8) {
        if (JClass* tc = rt.resolveClass(cn))
          jvmEnsureClinit(rt, tc);
      }
      std::vector<JVal> ca(pty.size() + (op != 0xb8 ? 1 : 0));
      for (size_t k = ca.size(); k-- > 0;)
        ca[k] = pop();
      JVal res;
      bool handled = false;
      if (op == 0xb6 || op == 0xb9) {
        if (!ca[0].p())
          jvmThrowOob(0, 0, 0);
        JHeader* rh = (JHeader*)ca[0].p();
        if (heapKind(rh) == HK_LAMBDA) {
          JLambdaBody* lb = (JLambdaBody*)(rh + 1);
          if (lb->info && lb->info->samName == mn && lb->info->samDesc == md) {
            std::vector<JVal> samArgs(ca.begin() + 1, ca.end());
            res = invokeLambda(rt, rh, samArgs);
            handled = true;
          }
        }
        JClass* dynCls = rh->cls;
        if (!handled && dynCls == rt.clsAnnoProxy)
          handled = jvmInvokeAnnoProxy(rh, mn.c_str(), md.c_str(), res);
        if (!handled && dynCls && dynCls->isArray && mn == "clone") {
          res = JVal::ofRef(jvmArrayClone(rh));
          handled = true;
        }
        if (!handled && dynCls && !dynCls->isBuiltin && !dynCls->lambdaInfo) {
          if (JMethod* tm = rt.findVirtualMethod(dynCls, mn, md)) {
            res = invokeMethod(rt, *tm->owner, *tm, ca);
            handled = true;
          }
        }
        if (!handled)
          handled = tryBuiltinCallHierarchy(rt, dynCls, mn, md, ca, pRaw, res);
        if (!handled)
          handled = tryBuiltinCall(rt, cn, mn, md, ca, pRaw, res);
      } else {
        if (op == 0xb7 && !ca[0].p())
          jvmThrowOob(0, 0, 0);
        handled = tryBuiltinCall(rt, cn, mn, md, ca, pRaw, res);
        if (!handled) {
          JClass* tc = rt.resolveClass(cn);
          JMethod* tm = rt.findMethod(tc, mn, md);
          if ((!tm || tm->isAbstract) && op == 0xb7 && tc)
            tm = rt.findIfaceDefaultMethod(tc, mn, md);
          if (!tc || !tm) {
            fprintf(stderr, "jvm: unresolved %s.%s%s\n", cn.c_str(), mn.c_str(), md.c_str());
            exit(1);
          }
          res = invokeMethod(rt, *tm->owner, *tm, ca);
          handled = true;
        }
      }
      if (!handled) {
        fprintf(stderr, "jvm: unresolved %s.%s%s\n", cn.c_str(), mn.c_str(), md.c_str());
        exit(1);
      }
      if (rty != JT_VOID)
        push(res);
      pc += (op == 0xb9 ? 5 : 3);
    } else if (op == 0xba) {
      // invokedynamic (StringConcatFactory.makeConcatWithConstants / makeConcat)
      uint16_t cpIdx = rdU2(code, pc + 1);
      const CpEntry& indy = cls.cp[cpIdx];
      std::string nm, md;
      cls.nameAndType((uint16_t)indy.u2, nm, md);
      std::vector<JType> pty;
      std::vector<char> pRaw;
      JType rty = JT_VOID;
      parseMethodDesc(md, pty, rty, &pRaw);
      std::vector<JVal> ca(pty.size());
      for (size_t k = ca.size(); k-- > 0;)
        ca[k] = pop();

      if (indy.u1 >= cls.bootstrapMethods.size()) {
        fprintf(stderr, "jvm: invalid bootstrap method index\n");
        exit(1);
      }
      const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
      std::string bCls, bNm, bDesc;
      if (bm.methodHandleIdx < cls.cp.size() && cls.cp[bm.methodHandleIdx].tag == CP_MethodHandle)
        cls.memberRef((uint16_t)cls.cp[bm.methodHandleIdx].u2, bCls, bNm, bDesc);
      if (bCls == "java/lang/invoke/StringConcatFactory") {
        void* sb = jvmSbNew();
        parseConcatRecipe(
            cls, bm, bNm, ca.size(),
            [&](size_t ai) {
              char r = pRaw[ai];
              if (r == 'Z')
                jvmSbAppendZ(sb, ca[ai].i());
              else if (r == 'C')
                jvmSbAppendC(sb, ca[ai].i());
              else if (r == 'I' || r == 'B' || r == 'S')
                jvmSbAppendI(sb, ca[ai].i());
              else if (r == 'J')
                jvmSbAppendL(sb, ca[ai].l());
              else if (r == 'F')
                jvmSbAppendF(sb, ca[ai].f());
              else if (r == 'D')
                jvmSbAppendD(sb, ca[ai].d());
              else
                jvmSbAppendObj(sb, ca[ai].p());
            },
            [&](const std::string& lit) { jvmSbAppendBytes(sb, lit.data(), lit.size()); });
        push(JVal::ofRef(jvmSbToString(sb)));
      } else if (bCls == "java/lang/invoke/LambdaMetafactory") {
        JLambdaInfo* linfo = rt.getOrCreateLambdaInfo(cls, cpIdx);
        if (!linfo) {
          fprintf(stderr, "jvm: invalid LambdaMetafactory site\n");
          exit(1);
        }
        std::vector<uint64_t> caps(ca.size());
        for (size_t k = 0; k < ca.size(); k++)
          caps[k] = ca[k].u;
        push(JVal::ofRef(jvmNewLambda(linfo, caps.data(), (int32_t)caps.size())));
      } else if (bCls == "java/lang/runtime/ObjectMethods" && bNm == "bootstrap") {
        JRecordBsmInfo* rinfo = rt.getOrCreateRecordBsmInfo(cls, cpIdx);
        if (!rinfo) {
          fprintf(stderr, "jvm: invalid ObjectMethods.bootstrap site\n");
          exit(1);
        }
        if (rinfo->opName == "equals")
          push(JVal::ofInt(jvmRecordEquals(rinfo, ca[0].p(), ca[1].p())));
        else if (rinfo->opName == "hashCode")
          push(JVal::ofInt(jvmRecordHashCode(rinfo, ca[0].p())));
        else
          push(JVal::ofRef(jvmRecordToString(rinfo, ca[0].p())));
      } else if (bCls == "java/lang/runtime/SwitchBootstraps" && (bNm == "typeSwitch" || bNm == "enumSwitch")) {
        JSwitchBsmInfo* sinfo = rt.getOrCreateSwitchBsmInfo(cls, cpIdx, bNm == "enumSwitch");
        if (!sinfo) {
          fprintf(stderr, "jvm: invalid SwitchBootstraps site\n");
          exit(1);
        }
        push(JVal::ofInt(jvmSwitchDispatch(sinfo, ca[0].p(), ca[1].i())));
      } else {
        fprintf(stderr, "jvm: unsupported invokedynamic bootstrap %s.%s\n", bCls.c_str(), bNm.c_str());
        exit(1);
      }
      pc += 5;
    } else if (op == 0xbb) {
      std::string cn = cls.className(rdU2(code, pc + 1));
      JClass* tc = rt.resolveClass(cn);
      if (!tc) {
        fprintf(stderr, "jvm: unresolved class %s\n", cn.c_str());
        exit(1);
      }
      jvmEnsureClinit(rt, tc);
      if (tc == rt.clsStringBuilder || tc->name == "java/lang/StringBuffer")
        push(JVal::ofRef(jvmSbNew()));
      else if (tc == rt.clsString)
        push(JVal::ofRef(jvmNewStringBox()));
      else
        push(JVal::ofRef(jvmNewObj(tc)));
      pc += 3;
    } else if (op == 0xbc) {
      push(JVal::ofRef(jvmNewArray(code[pc + 1], pop().i())));
      pc += 2;
    } else if (op == 0xbd) {
      std::string elemName = cls.className(rdU2(code, pc + 1));
      std::string arrName = (!elemName.empty() && elemName[0] == '[') ? ("[" + elemName) : ("[L" + elemName + ";");
      JClass* ac = rt.resolveArrayClass(arrName);
      push(JVal::ofRef(jvmNewRefArray(ac, pop().i())));
      pc += 3;
    } else if (op == 0xc5) {
      std::string arrName = cls.className(rdU2(code, pc + 1));
      int32_t ndims = code[pc + 3];
      std::vector<int32_t> dims((size_t)ndims);
      for (int32_t k = ndims; k-- > 0;)
        dims[(size_t)k] = pop().i();
      JClass* ac = rt.resolveArrayClass(arrName);
      push(JVal::ofRef(jvmMultiNewArray(ac, dims.data(), ndims)));
      pc += 4;
    } else if (op == 0xbe) {
      JHeader* h = (JHeader*)pop().p();
      if (!h)
        jvmThrowOob(0, 0, 0);
      push(JVal::ofInt(h->len));
      pc++;
    } else if (op == 0xbf) {
      jvmThrowObj(pop().p());
    } else if (op == 0xc0) {
      JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
      JVal v = pop();
      push(JVal::ofRef(jvmCheckCast(v.p(), tc)));
      pc += 3;
    } else if (op == 0xc1) {
      JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
      push(JVal::ofInt(jvmInstanceOf(pop().p(), tc)));
      pc += 3;
    } else if (op == 0xc2) {
      jvmMonitorEnter(pop().p());
      pc++;
    } else if (op == 0xc3) {
      jvmMonitorExit(pop().p());
      pc++;
    } else {
      fprintf(stderr, "jvm: unsupported opcode 0x%02x at pc=%zu in %s.%s\n", op, (size_t)pc, cls.name.c_str(), m.name.c_str());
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
      (op >= 0xb2 && op <= 0xb8) || op == 0xbb || op == 0xbd || op == 0xc0 || op == 0xc1 || op == 0xc6 || op == 0xc7)
    return 3;
  if (op == 0xc5)
    return 4;
  if (op == 0xb9 || op == 0xba || op == 0xc8)
    return 5;
  if (op == 0xc4)
    return code[pc + 1] == 0x84 ? 6 : 4;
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
  struct HostMeta {
    void* fn = nullptr;
    uint32_t sigCode = 0;
  };
  IRModule M;
  JitImage img;
  Obj obj;
  std::unordered_map<std::string, uint32_t> hostFnIdx;
  std::unordered_map<std::string, HostMeta> hostMeta;
  Vec<JitSym> hostSyms;
  std::vector<std::unique_ptr<std::string>> pinnedStrings;

  // Disjoint Java TBAA classes (Java is strongly typed: no unions or pointer punning).
  // 1..8: array element types; 32: TC_RO; 33..39: VM internal fields; 40..255: per-(owner,offset) fields.
  static constexpr u8 kTcArrBase = 1;  // 1..8 = kArrElem[0..7]
  static constexpr u8 kTcBump = 33;
  static constexpr u8 kTcArrLen = 34;
  static constexpr u8 kTcCls = 35;
  static constexpr u8 kTcAlData = 36;
  static constexpr u8 kTcAlSize = 37;
  static constexpr u8 kTcItrIdx = 38;
  static constexpr u8 kTcBoxVal = 39;
  static constexpr u8 kTcFieldBase = 40;
  std::unordered_map<uint64_t, u8> fieldTcMap;
  u8 nextFieldTc = kTcFieldBase;
  u32 simdF64Lanes = 0;
  u32 simdOuterCount = 0;
  u32 bceLoopCount = 0;

  u8 fieldTbaa(const JClass* owner, uint32_t offset, bool isStatic) {
    uint64_t key = ((uint64_t)(uintptr_t)owner << 16) ^ ((uint64_t)offset << 1) ^ (isStatic ? 1ULL : 0ULL);
    auto it = fieldTcMap.find(key);
    if (it != fieldTcMap.end())
      return it->second;
    u8 tc = nextFieldTc < 255 ? nextFieldTc++ : (u8)(kTcFieldBase + (uint32_t)((key * 2654435761ULL) >> 32) % (256u - kTcFieldBase));
    fieldTcMap.emplace(key, tc);
    return tc;
  }

  const char* pinStr(const std::string& s) {
    pinnedStrings.push_back(std::make_unique<std::string>(s));
    return pinnedStrings.back()->c_str();
  }

  struct HostSpec {
    const char* name;
    void* fn;
    const char* sig;
  };
  static const HostSpec* findHostSpec(std::string_view name) {
    static const HostSpec kVmHosts[] = {
        {"jvm_newarray", (void*)&jvmNewArray, "LII"},
        {"jvm_newrefarray", (void*)&jvmNewRefArray, "LLI"},
        {"jvm_multinewarray", (void*)&jvmMultiNewArray, "LLLI"},
        {"jvm_newobj", (void*)&jvmNewObj, "LL"},
        {"jvm_throw_oob", (void*)&jvmThrowOob, "VIII"},
        {"jvm_throw_obj", (void*)&jvmThrowObj, "VL"},
        {"jvm_instanceof", (void*)&jvmInstanceOf, "ILL"},
        {"jvm_checkcast", (void*)&jvmCheckCast, "LLL"},
        {"jvm_clinit", (void*)&jvmHostClinit, "VL"},
        {"jvm_invoke_method", (void*)&jvmInvokeMethodRaw, "JLLLI"},
        {"jvm_invoke_virtual", (void*)&jvmInvokeVirtualRaw, "JLLLLII"},
        {"jvm_builtin_call", (void*)&jvmBuiltinCallRaw, "JLLLLI"},
        {"jvm_try_invoke_method", (void*)&jvmTryInvokeMethodRaw, "JLLLI"},
        {"jvm_try_invoke_virtual", (void*)&jvmTryInvokeVirtualRaw, "JLLLLII"},
        {"jvm_try_builtin_call", (void*)&jvmTryBuiltinCallRaw, "JLLLLI"},
        {"jvm_try_host", (void*)&jvmTryHostCall, "JLLII"},
        {"jvm_pend_exc_ptr", (void*)&jvmPendExcPtr, "L"},
        {"jvm_set_oob", (void*)&jvmSetOob, "VIIILLI"},
        {"jvm_set_throw_obj", (void*)&jvmSetThrowObj, "VLLLI"},
        {"jvm_throwable_init", (void*)&jvmThrowableInit, "VLLLLLI"},
        {"jvm_monitorenter", (void*)&jvmMonitorEnter, "VL"},
        {"jvm_monitorexit", (void*)&jvmMonitorExit, "VL"},
        {"jvm_sync_enter", (void*)&jvmSyncEnter, "VL"},
        {"jvm_sync_exit", (void*)&jvmSyncExit, "VL"},
        {"jvm_arr_clone", (void*)&jvmArrayClone, "LL"},
        {"jvm_new_lambda", (void*)&jvmNewLambda, "LLLI"},
        {"jvm_record_equals", (void*)&jvmRecordEquals, "ILLL"},
        {"jvm_record_hashcode", (void*)&jvmRecordHashCode, "ILL"},
        {"jvm_record_tostring", (void*)&jvmRecordToString, "LLL"},
        {"jvm_switch_dispatch", (void*)&jvmSwitchDispatch, "ILLI"},
        {"jvm_new_strbox", (void*)&jvmNewStringBox, "L"},
        {"jvm_throwable_addsup", (void*)&jvmThrowableAddSuppressed, "VLL"},
        {"jvm_throwable_getsup", (void*)&jvmThrowableGetSuppressed, "LL"},
        {"jvm_sb_new", (void*)&jvmSbNew, "L"},
        {"jvm_sb_appbytes", (void*)&jvmSbAppendBytes, "LLLI"},
        {"jvm_frem", (void*)&jvmFrem, "FFF"},
        {"jvm_drem", (void*)&jvmDrem, "DDD"},
    };
    for (const HostSpec& h : kVmHosts)
      if (name == h.name)
        return &h;
    return nullptr;
  }

  uint32_t ensureHost(const char* name) {
    if (auto it = hostFnIdx.find(name); it != hostFnIdx.end())
      return it->second;
    void* fn = nullptr;
    const char* sig = nullptr;
    if (const HostSpec* hs = findHostSpec(name)) {
      fn = hs->fn;
      sig = hs->sig;
    } else {
      for (const BuiltinDesc& bd : kBuiltinDescs)
        if (std::string_view(name) == bd.host) {
          fn = bd.fn;
          sig = bd.sig;
          break;
        }
    }
    if (!fn || !sig) {
      fprintf(stderr, "jvm: unknown host helper %s\n", name);
      exit(1);
    }
    IRFunc* f = vmAddIRFunc(M, name, sigCharToIR(sig[0]), {}, false);
    for (size_t i = 1; sig[i]; i++)
      f->paramTy.push(sigCharToIR(sig[i]));
    f->nparams = f->paramTy.n;
    hostSyms.push(JitSym{name, fn});
    hostFnIdx[name] = f->index;
    hostMeta[name] = HostMeta{fn, sigToCode(sig)};
    return f->index;
  }

  bool lowerMethod(JvmRuntime& rt, JClass& cls, JMethod& m, IRFunc* f) {
    const uint8_t* code = m.code.data();
    size_t len = m.code.size();
    if (!len)
      return false;
    bool hasTry = !m.exHandlers.empty();

    // 1. Discover basic block leaders.
    std::vector<uint8_t> isLeader(len, 0);
    isLeader[0] = 1;
    auto mark = [&](size_t t) {
      if (t < len)
        isLeader[t] = 1;
    };
    if (hasTry) {
      for (const JExceptionHandler& eh : m.exHandlers) {
        mark(eh.startPc);
        mark(eh.endPc);
        mark(eh.handlerPc);
      }
    }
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
      } else if ((op >= 0xac && op <= 0xb1) || op == 0xbf)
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

    // Precompute matching exception handlers per basic block (uniform because startPc/endPc are leaders).
    std::vector<std::vector<uint32_t>> blkHandlers(nBlk);
    if (hasTry) {
      for (size_t bi = 0; bi < nBlk; bi++) {
        size_t bpc = blkPc[bi];
        for (uint32_t hi = 0; hi < (uint32_t)m.exHandlers.size(); hi++) {
          const JExceptionHandler& eh = m.exHandlers[hi];
          if (bpc >= eh.startPc && bpc < eh.endPc)
            blkHandlers[bi].push_back(hi);
        }
      }
    }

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
      auto popT = [&]() {
        JType t = stk.back();
        stk.pop_back();
        return t;
      };
      auto cpTy = [&](uint16_t idx) -> JType {
        uint8_t tg = cls.cp[idx].tag;
        return tg == CP_Float ? JT_FLOAT : tg == CP_Long                     ? JT_LONG
                                       : tg == CP_Double                     ? JT_DOUBLE
                                       : (tg == CP_String || tg == CP_Class) ? JT_REF
                                                                             : JT_INT;
      };
      while (pc < endPc && !term) {
        uint8_t op = code[pc];
        size_t nxt = pc + instrLen(code, pc);
        if (op == 0x00 || (op >= 0x74 && op <= 0x77) || op == 0xc0) {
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
        } else if (op == 0xc2 || op == 0xc3)
          popT();
        else if (op >= 0x57 && op <= 0x5f)
          applyStackOp(op, stk, isCat2);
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
        else if (op == 0xc4) {
          uint8_t sub = code[pc + 1];
          uint16_t idx = rdU2(code, pc + 2);
          if (sub == 0x84)
            useLoc(idx, JT_INT);
          else if (sub >= 0x15 && sub <= 0x19) {
            JType t = (JType)(JT_INT + (sub - 0x15));
            useLoc(idx, t);
            stk.push_back(t);
          } else if (sub >= 0x36 && sub <= 0x3a) {
            popT();
            useLoc(idx, (JType)(JT_INT + (sub - 0x36)));
          } else
            return false;
        } else if (op >= 0x85 && op <= 0x93) {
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
        } else if ((op >= 0xac && op <= 0xb1) || op == 0xbf) {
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
        } else if (op >= 0xb6 && op <= 0xb9) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size() + (op != 0xb8 ? 1 : 0); k--;)
            popT();
          if (rty != JT_VOID)
            stk.push_back(rty);
        } else if (op == 0xba) {
          uint16_t cpIdx = rdU2(code, pc + 1);
          std::string nm, md;
          cls.nameAndType((uint16_t)cls.cp[cpIdx].u2, nm, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size(); k--;)
            popT();
          if (rty != JT_VOID)
            stk.push_back(rty);
        } else if (op == 0xbc || op == 0xbd || op == 0xbe || op == 0xc1) {
          popT();
          stk.push_back((op == 0xbc || op == 0xbd) ? JT_REF : JT_INT);
        } else if (op == 0xc5) {
          for (uint8_t k = code[pc + 3]; k--;)
            popT();
          stk.push_back(JT_REF);
        } else
          return false;
        pc = nxt;
      }
      if (!term && endPc < len && !prop(endPc, stk))
        return false;
      if (hasTry && !blkHandlers[bi].empty()) {
        std::vector<JType> catchStk = {JT_REF};
        for (uint32_t hi : blkHandlers[bi])
          if (!prop(m.exHandlers[hi].handlerPc, catchStk))
            return false;
      }
    }

    // 3. Allocate RIR blocks and typed Op::Slots (SROA promotes all to SSA).
    Block* entry = f->newBlock(nullptr);
    std::vector<Block*> rirBlk(nBlk, nullptr);
    for (size_t i = 0; i < nBlk; i++)
      if (visited[i])
        rirBlk[i] = f->newBlock(nullptr);

    auto mkSlot = [&](u32 sz, u32 al) -> Inst* {
      u32 idx = f->slots.n;
      f->slots.push(Slot{sz, al});
      Inst* s = f->emitAt(entry, 0, Op::Slot, IT_W);
      s->imm = idx;
      return s;
    };
    auto mkValSlot = [&](int kind) -> Inst* {
      u32 sz = kind == 1 ? 4 : 8;
      return mkSlot(sz, sz);
    };
    std::vector<Inst*> locSlot(locUsed.size(), nullptr), stkSlot(stkUsed.size(), nullptr);
    for (size_t k = 0; k < locUsed.size(); k++)
      if (locUsed[k])
        locSlot[k] = mkValSlot((int)(k % 3));
    for (size_t k = 0; k < stkUsed.size(); k++)
      if (stkUsed[k])
        stkSlot[k] = mkValSlot((int)(k % 3));

    auto storeTo = [&](Block* b, Inst* slot, Inst* v) {
      f->emitEnd(b, Op::Store, IT_VOID, IRFunc::zeroLoc, slot, v)->size = v->ty == IT_F32 ? 4 : 8;
    };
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
    auto emitRawHostCall = [&](Block* b, const char* nm, u8 rty, std::initializer_list<Inst*> args) -> Inst* {
      Inst* c = f->emitEnd(b, Op::Call, rty);
      c->imm = ensureHost(nm);
      for (Inst* a : args)
        addArg(c, a);
      return c;
    };
    Inst* callArgsSlot = nullptr;
    u32 callArgsSlotIdx = ~0u;
    u32 callArgsCap = 0;
    auto getCallArgsSlot = [&](u32 needBytes) -> Inst* {
      if (!callArgsSlot) {
        callArgsSlotIdx = f->slots.n;
        f->slots.push(Slot{needBytes, 8});
        callArgsSlot = f->emitAt(entry, 0, Op::Slot, IT_W);
        callArgsSlot->imm = callArgsSlotIdx;
        callArgsCap = needBytes;
      } else if (needBytes > callArgsCap) {
        f->slots[callArgsSlotIdx].size = callArgsCap = needBytes;
      }
      return callArgsSlot;
    };

    Inst* syncSlot = nullptr;
    Inst* pendExcSlot = nullptr;
    {
      if (hasTry) {
        // Ensure every local slot has a dominating definition before any exceptional edge.
        for (size_t k = 0; k < locSlot.size(); k++) {
          if (!locSlot[k])
            continue;
          int kd = (int)(k % 3);
          u8 ty = kd == 1 ? IT_F32 : kd == 2 ? IT_F64
                                             : IT_W;
          storeTo(entry, locSlot[k], f->emitConstEnd(entry, 0, ty));
        }
        pendExcSlot = mkValSlot(0);
        storeTo(entry, pendExcSlot, emitRawHostCall(entry, "jvm_pend_exc_ptr", IT_W, {}));
      }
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
      if (m.isSynchronized) {
        syncSlot = mkValSlot(0);
        Inst* sobj = m.isStatic ? f->emitConstEnd(entry, (intptr_t)jvmClassObj(&cls), IT_W)
                                : loadFrom(entry, locSlot[0], IT_W);
        storeTo(entry, syncSlot, sobj);
        emitRawHostCall(entry, "jvm_sync_enter", IT_VOID, {sobj});
      }
    }

    // Build reusable catch-dispatch blocks per unique handler list (only when hasTry).
    std::vector<std::pair<std::vector<uint32_t>, Block*>> catchDispCache;
    auto getCatchDispatch = [&](const std::vector<uint32_t>& hlist) -> Block* {
      if (hlist.empty())
        return nullptr;
      for (auto& kv : catchDispCache)
        if (kv.first == hlist)
          return kv.second;
      Block* head = f->newBlock(nullptr);
      catchDispCache.push_back({hlist, head});
      Block* b = head;
      Inst* pendAddr = loadFrom(b, pendExcSlot, IT_W);
      Inst* exc = f->emitEnd(b, Op::Load, IT_W, IRFunc::zeroLoc, pendAddr);
      exc->size = 8;
      bool caughtAll = false;
      for (uint32_t hi : hlist) {
        const JExceptionHandler& eh = m.exHandlers[hi];
        Block* targetBlk = rirBlk[(size_t)pcToBlk[eh.handlerPc]];
        if (eh.catchType == 0) {
          f->emitEnd(b, Op::Store, IT_VOID, IRFunc::zeroLoc, pendAddr, f->emitConstEnd(b, 0, IT_W))->size = 8;
          storeTo(b, stkSlot[0], exc);
          irEmitBr(f, b, targetBlk, IRFunc::zeroLoc);
          caughtAll = true;
          break;
        }
        JClass* catchCls = rt.resolveClass(cls.className(eh.catchType));
        Inst* ok = emitRawHostCall(b, "jvm_instanceof", IT_W, {exc, f->emitConstEnd(b, (intptr_t)catchCls, IT_W)});
        Block* takeB = f->newBlock(nullptr);
        Block* nextB = f->newBlock(nullptr);
        irEmitCondBr(f, b, ok, takeB, nextB, IRFunc::zeroLoc);
        Inst* pa2 = loadFrom(takeB, pendExcSlot, IT_W);
        f->emitEnd(takeB, Op::Store, IT_VOID, IRFunc::zeroLoc, pa2, f->emitConstEnd(takeB, 0, IT_W))->size = 8;
        storeTo(takeB, stkSlot[0], exc);
        irEmitBr(f, takeB, targetBlk, IRFunc::zeroLoc);
        b = nextB;
      }
      if (!caughtAll) {
        emitRawHostCall(b, "jvm_throw_obj", IT_VOID, {exc});
        f->emitEnd(b, Op::Ret, IT_VOID)->imm = RET_NEVER;
      }
      return head;
    };

    // 3b. Identify local slots guaranteed non-null (immutable `this` and locals only assigned fresh allocations).
    size_t paramSlots = m.isStatic ? 0 : 1;
    for (JType t : m.params)
      paramSlots += isCat2(t) ? 2 : 1;
    std::vector<uint32_t> astoreCnt(m.maxLocals + 2, 0);
    std::vector<uint8_t> astoreAllNonNull(m.maxLocals + 2, 1);
    for (size_t bi = 0; bi < nBlk; bi++) {
      if (!visited[bi])
        continue;
      std::vector<uint8_t> nnStk(entryStk[bi].size(), 0);
      auto nnPop = [&]() -> uint8_t {
        if (nnStk.empty())
          return 0;
        uint8_t v = nnStk.back();
        nnStk.pop_back();
        return v;
      };
      for (size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len; pc < endPc;) {
        uint8_t op = code[pc];
        size_t nxt = pc + instrLen(code, pc);
        if (op == 0xbb || op == 0xbc || op == 0xbd || op == 0xc5) {
          if (op == 0xbc || op == 0xbd)
            nnPop();
          else if (op == 0xc5)
            for (uint8_t k = code[pc + 3]; k--;)
              nnPop();
          nnStk.push_back(1);
        } else if (op == 0x12 || op == 0x13 || op == 0x14) {
          uint16_t ci = op == 0x12 ? code[pc + 1] : rdU2(code, pc + 1);
          nnStk.push_back(ci < cls.cp.size() && (cls.cp[ci].tag == CP_String || cls.cp[ci].tag == CP_Class) ? 1 : 0);
        } else if (op == 0x3a || (op >= 0x4b && op <= 0x4e) || (op == 0xc4 && code[pc + 1] == 0x3a)) {
          size_t dstLoc = op == 0x3a ? code[pc + 1] : (op == 0xc4 ? rdU2(code, pc + 2) : (size_t)(op - 0x4b));
          uint8_t v = nnPop();
          if (dstLoc < astoreCnt.size()) {
            astoreCnt[dstLoc]++;
            if (!v)
              astoreAllNonNull[dstLoc] = 0;
          }
        } else if (op == 0x59) {
          nnStk.push_back(nnStk.empty() ? 0 : nnStk.back());
        } else if (op == 0x57 || op == 0xc2 || op == 0xc3) {
          nnPop();
        } else if (op == 0x5f && nnStk.size() >= 2) {
          std::swap(nnStk[nnStk.size() - 1], nnStk[nnStk.size() - 2]);
        } else if (op >= 0xb6 && op <= 0xb9) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size() + (op != 0xb8 ? 1 : 0); k--;)
            nnPop();
          if (rty != JT_VOID)
            nnStk.push_back(0);
        } else if (op == 0xba) {
          uint16_t cpIdx = rdU2(code, pc + 1);
          std::string nm, md;
          cls.nameAndType((uint16_t)cls.cp[cpIdx].u2, nm, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size(); k--;)
            nnPop();
          if (rty != JT_VOID)
            nnStk.push_back(1);
        } else if ((op >= 0x01 && op <= 0x11) || (op >= 0x15 && op <= 0x2d) || (op == 0xc4 && code[pc + 1] >= 0x15 && code[pc + 1] <= 0x19)) {
          nnStk.push_back(0);
        } else if ((op >= 0x36 && op <= 0x4e) || (op == 0xc4 && code[pc + 1] >= 0x36 && code[pc + 1] <= 0x3a) || op == 0xb3) {
          nnPop();
        } else if (op >= 0x2e && op <= 0x35) {
          nnPop();
          nnPop();
          nnStk.push_back(0);
        } else if (op >= 0x4f && op <= 0x56) {
          nnPop();
          nnPop();
          nnPop();
        } else if (op >= 0x60 && op <= 0x73) {
          nnPop();
          nnPop();
          nnStk.push_back(0);
        } else if (op >= 0x78 && op <= 0x83) {
          nnPop();
          nnPop();
          nnStk.push_back(0);
        } else if (op >= 0x94 && op <= 0x98) {
          nnPop();
          nnPop();
          nnStk.push_back(0);
        } else if (op == 0xb2) {
          nnStk.push_back(0);
        } else if (op == 0xb4) {
          nnPop();
          nnStk.push_back(0);
        } else if (op == 0xb5) {
          nnPop();
          nnPop();
        } else if (op == 0xbe || op == 0xc1 || (op >= 0x85 && op <= 0x93)) {
          nnPop();
          nnStk.push_back(0);
        } else if (op == 0x00 || (op >= 0x74 && op <= 0x77) || op == 0x84 || op == 0xc0 || (op == 0xc4 && code[pc + 1] == 0x84)) {
        } else {
          nnStk.clear();
        }
        pc = nxt;
      }
    }
    std::vector<uint8_t> locAlwaysNonNull(m.maxLocals + 2, 0);
    if (!m.isStatic && astoreCnt[0] == 0)
      locAlwaysNonNull[0] = 1;
    for (size_t li = paramSlots; li < astoreCnt.size(); li++)
      if (astoreCnt[li] > 0 && astoreAllNonNull[li])
        locAlwaysNonNull[li] = 1;

    // 3c. Counted-Loop Range-Check & Null-Check Hoisting (BCE / Preheader Versioning) analysis.
    struct BoundExpr {
      enum Kind : uint8_t { NONE,
                            CONST,
                            LOC,
                            ARRLEN,
                            FIELD_ARRLEN } kind = NONE;
      int32_t loc = -1;
      int64_t delta = 0;
      JClass* fieldOwner = nullptr;
      uint32_t fieldOff = 0;
    };
    struct BceAccess {
      size_t pc;
      int32_t arrLoc;
      int32_t ivIdx;  // 0 = primary iv, 1 = secondary iv (two-pointer)
      int64_t off;
      JClass* fieldOwner = nullptr;
      uint32_t fieldOff = 0;
    };
    struct NullAccess {
      size_t pc;
      int32_t arrLoc;
      JClass* fieldOwner = nullptr;
      uint32_t fieldOff = 0;
    };
    struct BceLoop {
      size_t hdr = 0;
      std::vector<size_t> body;
      std::vector<uint8_t> inLoop;
      bool isTwoPtr = false;
      bool isDown = false;
      bool isLe = false;
      int32_t ivLoc = -1, iv2Loc = -1;
      BoundExpr bound;
      bool hasStepLoc = false;
      int32_t stepLoc = -1;
      int32_t stepConst = 0;
      size_t updPc = ~size_t(0), upd2Pc = ~size_t(0);
      std::vector<BceAccess> bceAcc;
      std::vector<NullAccess> nullAcc;
    };
    std::vector<BceLoop> bceLoops;
    std::vector<BceLoop> allCountedLoops;
    struct SimdOuterLoop {
      size_t outerIdx = 0;
      size_t innerIdx = 0;
      size_t iExit = 0;
      std::vector<size_t> preBlks;
      std::vector<size_t> iBodyBlks;  // blocks inside I excluding iHdr, bBreak, and trailing iinc-only latch
      size_t iCmpBlk = 0;             // for Shape B: block ending with dcmp + if
      size_t iBreakBlk = ~size_t(0);  // for Shape B: break arm (optional)
      size_t iContBlk = ~size_t(0);   // for Shape B: continue arm
      bool hasEarlyExit = false;
      bool breakOnTaken = false;  // true if dcmp+if taken branch is break
      uint8_t cmpOp = 0;          // 0x97 (dcmpl) or 0x98 (dcmpg)
      uint8_t brOp = 0;           // 0x99..0x9e
      int32_t flagLoc = -1;
      int32_t flagInitVal = 0;
      int32_t flagExitVal = 1;
      BoundExpr kInit;
      std::vector<size_t> postBlks;
      std::vector<int32_t> vecDLocs;       // double locals carried across iHdr
      std::vector<int32_t> liveOutDLocs;   // double locals read after I
      std::vector<int32_t> innerReadArrs;  // invariant double[] read at kLoc inside I
      std::vector<int32_t> postWriteArrs;  // invariant arrays written in postBlks (for alias check)
      std::vector<BceAccess> postBceAcc;   // array accesses in postBlks indexed by xLoc + off
      bool innerUsesKAsF64 = false;
      bool needsIntRangeGuard = false;
      bool needsMulRangeGuard = false;
    };
    std::vector<SimdOuterLoop> simdLoops;
    std::vector<std::vector<size_t>> cfgSucc, cfgPred;
    std::vector<std::vector<uint8_t>> dom;
    if (nBlk <= 512) {
      // Build bytecode CFG & dominators.
      cfgSucc.resize(nBlk);
      cfgPred.resize(nBlk);
      auto addCfgEdge = [&](size_t u, size_t v) {
        if (v >= nBlk || !visited[v])
          return;
        for (size_t x : cfgSucc[u])
          if (x == v)
            return;
        cfgSucc[u].push_back(v);
        cfgPred[v].push_back(u);
      };
      for (size_t bi = 0; bi < nBlk; bi++) {
        if (!visited[bi])
          continue;
        size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len;
        bool term = false;
        while (pc < endPc && !term) {
          uint8_t op = code[pc];
          size_t nxt = pc + instrLen(code, pc);
          if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
            addCfgEdge(bi, (size_t)pcToBlk[(size_t)((intptr_t)pc + rdS2(code, pc + 1))]);
            addCfgEdge(bi, (size_t)pcToBlk[nxt]);
            term = true;
          } else if (op == 0xa7 || op == 0xc8) {
            addCfgEdge(bi, (size_t)pcToBlk[(size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1)))]);
            term = true;
          } else if (op == 0xaa || op == 0xab) {
            size_t p = (pc + 4) & ~(size_t)3;
            addCfgEdge(bi, (size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p))]);
            if (op == 0xaa)
              for (int32_t i = 0, n = rdS4(code, p + 8) - rdS4(code, p + 4); i <= n; i++)
                addCfgEdge(bi, (size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4))]);
            else
              for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
                addCfgEdge(bi, (size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8))]);
            term = true;
          } else if ((op >= 0xac && op <= 0xb1) || op == 0xbf) {
            term = true;
          }
          pc = nxt;
        }
        if (!term && endPc < len)
          addCfgEdge(bi, (size_t)pcToBlk[endPc]);
      }

      // Compute dominators (dom[b][a] == 1 iff a dominates b).
      dom.assign(nBlk, std::vector<uint8_t>(nBlk, 1));
      std::fill(dom[0].begin(), dom[0].end(), 0);
      dom[0][0] = 1;
      bool changed = true;
      while (changed) {
        changed = false;
        for (size_t b = 1; b < nBlk; b++) {
          if (!visited[b] || cfgPred[b].empty())
            continue;
          std::vector<uint8_t> nd(nBlk, 1);
          for (size_t p : cfgPred[b])
            for (size_t k = 0; k < nBlk; k++)
              nd[k] &= dom[p][k];
          nd[b] = 1;
          if (nd != dom[b]) {
            dom[b] = std::move(nd);
            changed = true;
          }
        }
      }

      // Group back-edges by header and collect natural loops.
      std::vector<std::vector<size_t>> hdrLatches(nBlk);
      for (size_t u = 0; u < nBlk; u++)
        if (visited[u])
          for (size_t v : cfgSucc[u])
            if (dom[u][v])
              hdrLatches[v].push_back(u);

      auto readIload = [&](size_t pc) -> int32_t {
        uint8_t op = code[pc];
        if (op == 0x15)
          return code[pc + 1];
        if (op >= 0x1a && op <= 0x1d)
          return (int32_t)(op - 0x1a);
        if (op == 0xc4 && code[pc + 1] == 0x15)
          return rdU2(code, pc + 2);
        return -1;
      };
      auto readAload = [&](size_t pc) -> int32_t {
        uint8_t op = code[pc];
        if (op == 0x19)
          return code[pc + 1];
        if (op >= 0x2a && op <= 0x2d)
          return (int32_t)(op - 0x2a);
        if (op == 0xc4 && code[pc + 1] == 0x19)
          return rdU2(code, pc + 2);
        return -1;
      };
      auto readIconst = [&](size_t pc, int64_t& out) -> bool {
        uint8_t op = code[pc];
        if (op >= 0x02 && op <= 0x08) {
          out = (int32_t)op - 3;
          return true;
        }
        if (op == 0x10) {
          out = (int8_t)code[pc + 1];
          return true;
        }
        if (op == 0x11) {
          out = rdS2(code, pc + 1);
          return true;
        }
        if (op == 0x12 || op == 0x13) {
          uint16_t ci = op == 0x12 ? code[pc + 1] : rdU2(code, pc + 1);
          if (ci < cls.cp.size() && cls.cp[ci].tag == CP_Integer) {
            out = (int32_t)cls.cp[ci].i64;
            return true;
          }
        }
        return false;
      };

      for (size_t hdr = 0; hdr < nBlk; hdr++) {
        if (hdrLatches[hdr].empty() || !entryStk[hdr].empty())
          continue;
        std::vector<uint8_t> inL(nBlk, 0);
        std::vector<size_t> body;
        inL[hdr] = 1;
        body.push_back(hdr);
        std::vector<size_t> q;
        for (size_t lat : hdrLatches[hdr])
          if (!inL[lat]) {
            inL[lat] = 1;
            body.push_back(lat);
            q.push_back(lat);
          }
        while (!q.empty()) {
          size_t x = q.back();
          q.pop_back();
          for (size_t p : cfgPred[x])
            if (!inL[p]) {
              inL[p] = 1;
              body.push_back(p);
              q.push_back(p);
            }
        }
        if (body.size() > 24)
          continue;
        // Require single-entry natural loop and no try-catch inside the loop body.
        bool badLoop = false;
        for (size_t b : body) {
          if (hasTry && !blkHandlers[b].empty()) {
            badLoop = true;
            break;
          }
          if (b != hdr)
            for (size_t p : cfgPred[b])
              if (!inL[p]) {
                badLoop = true;
                break;
              }
          if (badLoop)
            break;
        }
        if (badLoop)
          continue;

        // Find all written locals, field writes, calls, and count int writes per local inside the loop.
        std::vector<uint8_t> locWritten(m.maxLocals + 2, 0);
        std::vector<uint32_t> intWriteCnt(m.maxLocals + 2, 0);
        bool loopHasCall = false;
        std::vector<std::pair<JClass*, uint32_t>> writtenFields;
        auto isFieldInv = [&](JClass* owner, uint32_t foff) -> bool {
          if (loopHasCall || !owner)
            return false;
          for (const auto& wf : writtenFields)
            if (wf.first == owner && wf.second == foff)
              return false;
          return true;
        };
        struct IntUpdate {
          size_t blk = 0, pc = 0;
          bool isIinc = false, isAddLoc = false;
          int32_t stepConst = 0, stepLoc = -1;
        };
        std::vector<IntUpdate> intUpd(m.maxLocals + 2);
        for (size_t b : body) {
          std::vector<size_t> pcs;
          for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc; pc += instrLen(code, pc))
            pcs.push_back(pc);
          for (size_t idx = 0; idx < pcs.size(); idx++) {
            size_t pc = pcs[idx];
            uint8_t op = code[pc];
            if (op >= 0xb6 && op <= 0xba)
              loopHasCall = true;
            else if (op == 0xb5) {
              std::string cn, fn, fd;
              cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
              JClass* owner = nullptr;
              if (JField* jf = rt.findField(rt.resolveClass(cn), fn, &owner); jf && owner)
                writtenFields.push_back({owner, jf->offset});
              else
                loopHasCall = true;
            }
            int32_t wloc = -1;
            bool isIntW = false;
            if (op >= 0x36 && op <= 0x4e) {
              wloc = op <= 0x3a ? code[pc + 1] : (int32_t)((op - 0x3b) & 3);
              isIntW = (op == 0x36 || (op >= 0x3b && op <= 0x3e));
            } else if (op == 0x84) {
              wloc = code[pc + 1];
              isIntW = true;
            } else if (op == 0xc4 && (code[pc + 1] == 0x84 || (code[pc + 1] >= 0x36 && code[pc + 1] <= 0x3a))) {
              wloc = rdU2(code, pc + 2);
              isIntW = (code[pc + 1] == 0x84 || code[pc + 1] == 0x36);
            }
            if (wloc >= 0 && (size_t)wloc < locWritten.size()) {
              locWritten[(size_t)wloc] = 1;
              if (isIntW) {
                intWriteCnt[(size_t)wloc]++;
                IntUpdate u;
                u.blk = b;
                u.pc = pc;
                if (op == 0x84) {
                  u.isIinc = true;
                  u.stepConst = (int8_t)code[pc + 2];
                } else if (op == 0xc4 && code[pc + 1] == 0x84) {
                  u.isIinc = true;
                  u.stepConst = rdS2(code, pc + 4);
                } else if (idx >= 3 && code[pcs[idx - 1]] == 0x60) {
                  // iload a; iload b; iadd; istore wloc
                  int32_t l1 = readIload(pcs[idx - 3]);
                  int32_t l2 = readIload(pcs[idx - 2]);
                  if (l1 == wloc && l2 >= 0) {
                    u.isAddLoc = true;
                    u.stepLoc = l2;
                  } else if (l2 == wloc && l1 >= 0) {
                    u.isAddLoc = true;
                    u.stepLoc = l1;
                  }
                }
                intUpd[(size_t)wloc] = u;
              }
            }
          }
        }

        BceLoop cand;
        cand.hdr = hdr;
        cand.body = body;
        cand.inLoop = inL;
        bool matched = false;

        // Form 1: Top-tested `for` loop in `hdr` (both upward and downward counted loops).
        {
          std::vector<size_t> hpcs;
          for (size_t pc = blkPc[hdr], endPc = hdr + 1 < nBlk ? blkPc[hdr + 1] : len; pc < endPc; pc += instrLen(code, pc))
            hpcs.push_back(pc);
          if (!hpcs.empty()) {
            size_t brPc = hpcs.back();
            uint8_t brOp = code[brPc];
            bool isZeroCmp = (brOp >= 0x99 && brOp <= 0x9e);
            bool isTwoCmp = (brOp >= 0x9f && brOp <= 0xa4);
            if ((isZeroCmp && hpcs.size() >= 2) || (isTwoCmp && hpcs.size() >= 3)) {
              size_t tb = (size_t)pcToBlk[(size_t)((intptr_t)brPc + rdS2(code, brPc + 1))];
              size_t fb = (size_t)pcToBlk[brPc + 3];
              bool exitOnTaken = (!inL[tb] && inL[fb]);
              bool exitOnFall = (inL[tb] && !inL[fb]);
              if (exitOnTaken || exitOnFall) {
                struct HVal {
                  enum K { NONE,
                           LOC,
                           CONST,
                           ARRLEN,
                           FIELD_ARR,
                           FIELD_ARRLEN } k = NONE;
                  int32_t loc = -1;
                  int64_t delta = 0;
                  JClass* fieldOwner = nullptr;
                  uint32_t fieldOff = 0;
                };
                std::vector<HVal> hstk;
                bool hOk = true;
                for (size_t i = 0; i + 1 < hpcs.size(); i++) {
                  size_t pc = hpcs[i];
                  uint8_t op = code[pc];
                  int32_t il = readIload(pc), al = readAload(pc);
                  int64_t cv = 0;
                  if (il >= 0)
                    hstk.push_back({HVal::LOC, il, 0});
                  else if (al >= 0)
                    hstk.push_back({HVal::LOC, al, 0});
                  else if (readIconst(pc, cv))
                    hstk.push_back({HVal::CONST, -1, cv});
                  else if (op == 0xb4 && !hstk.empty() && hstk.back().k == HVal::LOC && hstk.back().delta == 0) {
                    std::string cn, fn, fd;
                    cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
                    JClass* owner = nullptr;
                    JField* jf = rt.findField(rt.resolveClass(cn), fn, &owner);
                    if (jf && jf->ty == JT_REF && !fd.empty() && fd[0] == '[' && isFieldInv(owner, jf->offset)) {
                      hstk.back().k = HVal::FIELD_ARR;
                      hstk.back().fieldOwner = owner;
                      hstk.back().fieldOff = jf->offset;
                    } else {
                      hOk = false;
                      break;
                    }
                  } else if (op == 0xbe && !hstk.empty() && (hstk.back().k == HVal::LOC || hstk.back().k == HVal::FIELD_ARR)) {
                    hstk.back().k = hstk.back().k == HVal::LOC ? HVal::ARRLEN : HVal::FIELD_ARRLEN;
                  } else if ((op == 0x60 || op == 0x64) && hstk.size() >= 2) {
                    HVal rhs = hstk.back();
                    hstk.pop_back();
                    HVal lhs = hstk.back();
                    hstk.pop_back();
                    auto isAddable = [](HVal::K k) {
                      return k == HVal::LOC || k == HVal::ARRLEN || k == HVal::FIELD_ARRLEN || k == HVal::CONST;
                    };
                    if (rhs.k == HVal::CONST && isAddable(lhs.k)) {
                      lhs.delta += (op == 0x60 ? rhs.delta : -rhs.delta);
                      hstk.push_back(lhs);
                    } else if (op == 0x60 && lhs.k == HVal::CONST && isAddable(rhs.k)) {
                      rhs.delta += lhs.delta;
                      hstk.push_back(rhs);
                    } else {
                      hOk = false;
                      break;
                    }
                  } else {
                    hOk = false;
                    break;
                  }
                }
                if (isZeroCmp && hOk && hstk.size() == 1)
                  hstk.push_back({HVal::CONST, -1, 0});
                if (hOk && hstk.size() == 2) {
                  // Normalize comparison code to 0..5: 0=eq, 1=ne, 2=lt, 3=ge, 4=gt, 5=le.
                  int cmpK = isZeroCmp ? (brOp - 0x99) : (brOp - 0x9f);
                  // Convert exitOnTaken to "continue" predicate by inverting: lt<->ge, gt<->le.
                  static constexpr int kInv[6] = {1, 0, 3, 2, 5, 4};
                  int contK = exitOnTaken ? kInv[cmpK] : cmpK;
                  HVal lhs = hstk[0], rhs = hstk[1];
                  // Ensure IV is on lhs (if rhs is the single-written IV, flip lhs<->rhs and contK).
                  auto isIvCand = [&](const HVal& v) {
                    return v.k == HVal::LOC && v.delta == 0 && v.loc >= 0 &&
                           (size_t)v.loc < intWriteCnt.size() && intWriteCnt[(size_t)v.loc] == 1;
                  };
                  if (!isIvCand(lhs) && isIvCand(rhs)) {
                    std::swap(lhs, rhs);
                    static constexpr int kSwap[6] = {0, 1, 4, 5, 2, 3};
                    contK = kSwap[contK];
                  }
                  bool contUp = (contK == 2 || contK == 5);    // iv < rhs or iv <= rhs
                  bool contDown = (contK == 4 || contK == 3);  // iv > rhs or iv >= rhs
                  bool contLe = (contK == 5 || contK == 3);    // inclusive bound
                  if ((contUp || contDown) && isIvCand(lhs)) {
                    const IntUpdate& u = intUpd[(size_t)lhs.loc];
                    bool boundInv = (rhs.k == HVal::CONST) ||
                                    ((rhs.k == HVal::LOC || rhs.k == HVal::ARRLEN || rhs.k == HVal::FIELD_ARRLEN) && rhs.loc >= 0 &&
                                     (size_t)rhs.loc < locWritten.size() && !locWritten[(size_t)rhs.loc]);
                    bool stepOk = contUp ? ((u.isIinc && u.stepConst > 0) ||
                                            (u.isAddLoc && u.stepLoc >= 0 && (size_t)u.stepLoc < locWritten.size() && !locWritten[(size_t)u.stepLoc]))
                                         : (u.isIinc && u.stepConst < 0);
                    // Require single-latch update dominating all latches with no array access after it in updBlk.
                    bool updDomAll = stepOk;
                    for (size_t lat : hdrLatches[hdr])
                      if (!dom[lat][u.blk])
                        updDomAll = false;
                    if (updDomAll) {
                      for (size_t s : cfgSucc[u.blk])
                        if (inL[s] && s != hdr)
                          updDomAll = false;
                      size_t uEnd = u.blk + 1 < nBlk ? blkPc[u.blk + 1] : len;
                      for (size_t p2 = u.pc + instrLen(code, u.pc); p2 < uEnd; p2 += instrLen(code, p2))
                        if ((code[p2] >= 0x2e && code[p2] <= 0x35) || (code[p2] >= 0x4f && code[p2] <= 0x56))
                          updDomAll = false;
                    }
                    if (boundInv && updDomAll) {
                      cand.ivLoc = lhs.loc;
                      cand.isDown = contDown;
                      cand.isLe = contLe;
                      cand.bound.kind = rhs.k == HVal::CONST    ? BoundExpr::CONST
                                        : rhs.k == HVal::LOC    ? BoundExpr::LOC
                                        : rhs.k == HVal::ARRLEN ? BoundExpr::ARRLEN
                                                                : BoundExpr::FIELD_ARRLEN;
                      cand.bound.loc = rhs.loc;
                      cand.bound.delta = rhs.delta;
                      cand.bound.fieldOwner = rhs.fieldOwner;
                      cand.bound.fieldOff = rhs.fieldOff;
                      cand.hasStepLoc = u.isAddLoc;
                      cand.stepLoc = u.stepLoc;
                      cand.stepConst = u.stepConst;
                      cand.updPc = u.isIinc ? u.pc : (u.pc > 0 ? u.pc - 1 : ~size_t(0));
                      matched = true;
                    }
                  }
                }
              }
            }
          }
        }

        // Form 2: Bottom-tested two-pointer `do { ... i++; j--; } while (i < j)`.
        if (!matched && hdrLatches[hdr].size() == 1) {
          size_t lat = hdrLatches[hdr][0];
          std::vector<size_t> lpcs;
          for (size_t pc = blkPc[lat], endPc = lat + 1 < nBlk ? blkPc[lat + 1] : len; pc < endPc; pc += instrLen(code, pc))
            lpcs.push_back(pc);
          if (lpcs.size() >= 3) {
            size_t brPc = lpcs.back();
            uint8_t brOp = code[brPc];
            if (brOp == 0xa1 || brOp == 0xa4) {
              size_t tb = (size_t)pcToBlk[(size_t)((intptr_t)brPc + rdS2(code, brPc + 1))];
              size_t fb = (size_t)pcToBlk[brPc + 3];
              int32_t l1 = readIload(lpcs[lpcs.size() - 3]);
              int32_t l2 = readIload(lpcs[lpcs.size() - 2]);
              if (tb == hdr && !inL[fb] && l1 >= 0 && l2 >= 0 && l1 != l2 &&
                  (size_t)l1 < intWriteCnt.size() && (size_t)l2 < intWriteCnt.size() &&
                  intWriteCnt[(size_t)l1] == 1 && intWriteCnt[(size_t)l2] == 1) {
                const IntUpdate& u1 = intUpd[(size_t)l1];
                const IntUpdate& u2 = intUpd[(size_t)l2];
                if (u1.blk == lat && u2.blk == lat && u1.isIinc && u2.isIinc && u1.stepConst == 1 && u2.stepConst == -1) {
                  size_t minUpdPc = std::min(u1.pc, u2.pc);
                  bool afterArr = false;
                  for (size_t p2 = minUpdPc; p2 < brPc; p2 += instrLen(code, p2))
                    if ((code[p2] >= 0x2e && code[p2] <= 0x35) || (code[p2] >= 0x4f && code[p2] <= 0x56))
                      afterArr = true;
                  if (!afterArr) {
                    cand.isTwoPtr = true;
                    cand.isLe = (brOp == 0xa4);
                    cand.ivLoc = l1;
                    cand.iv2Loc = l2;
                    cand.updPc = u1.pc;
                    cand.upd2Pc = u2.pc;
                    matched = true;
                  }
                }
              }
            }
          }
        }

        if (!matched)
          continue;

        // Scan body blocks symbolically for invariant (local or field-backed) array accesses indexed by IV (+ const offset).
        struct Sym {
          enum K : uint8_t { NONE,
                             ARR,
                             FIELD_ARR,
                             IV,
                             CONST } k = NONE;
          int32_t id = -1;
          int64_t val = 0;
          JClass* fieldOwner = nullptr;
          uint32_t fieldOff = 0;
        };
        for (size_t b : body) {
          std::vector<Sym> sstk(entryStk[b].size());
          auto sPop = [&]() -> Sym {
            if (sstk.empty())
              return {};
            Sym v = sstk.back();
            sstk.pop_back();
            return v;
          };
          for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc;) {
            uint8_t op = code[pc];
            size_t nxt = pc + instrLen(code, pc);
            int32_t il = readIload(pc), al = readAload(pc);
            int64_t cv = 0;
            if (il >= 0) {
              if (il == cand.ivLoc)
                sstk.push_back({Sym::IV, 0, 0});
              else if (cand.isTwoPtr && il == cand.iv2Loc)
                sstk.push_back({Sym::IV, 1, 0});
              else
                sstk.push_back({});
            } else if (al >= 0) {
              if ((size_t)al < locWritten.size() && !locWritten[(size_t)al])
                sstk.push_back({Sym::ARR, al, 0});
              else
                sstk.push_back({});
            } else if (readIconst(pc, cv)) {
              sstk.push_back({Sym::CONST, -1, cv});
            } else if (op == 0x60 || op == 0x64) {
              Sym rhs = sPop(), lhs = sPop();
              if (lhs.k == Sym::IV && rhs.k == Sym::CONST)
                sstk.push_back({Sym::IV, lhs.id, lhs.val + (op == 0x60 ? rhs.val : -rhs.val)});
              else if (op == 0x60 && lhs.k == Sym::CONST && rhs.k == Sym::IV)
                sstk.push_back({Sym::IV, rhs.id, rhs.val + lhs.val});
              else
                sstk.push_back({});
            } else if (op == 0xb4) {
              Sym recv = sPop();
              if (recv.k == Sym::ARR) {
                std::string cn, fn, fd;
                cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
                JClass* owner = nullptr;
                JField* jf = rt.findField(rt.resolveClass(cn), fn, &owner);
                if (jf && jf->ty == JT_REF && !fd.empty() && fd[0] == '[' && isFieldInv(owner, jf->offset))
                  sstk.push_back({Sym::FIELD_ARR, recv.id, 0, owner, jf->offset});
                else
                  sstk.push_back({});
              } else {
                sstk.push_back({});
              }
            } else if (op >= 0x2e && op <= 0x35) {
              Sym idxS = sPop(), arrS = sPop();
              if (arrS.k == Sym::ARR || arrS.k == Sym::FIELD_ARR) {
                if (idxS.k == Sym::IV)
                  cand.bceAcc.push_back({pc, arrS.id, idxS.id, idxS.val, arrS.fieldOwner, arrS.fieldOff});
                else
                  cand.nullAcc.push_back({pc, arrS.id, arrS.fieldOwner, arrS.fieldOff});
              }
              sstk.push_back({});
            } else if (op >= 0x4f && op <= 0x56) {
              sPop();
              Sym idxS = sPop(), arrS = sPop();
              if (arrS.k == Sym::ARR || arrS.k == Sym::FIELD_ARR) {
                if (idxS.k == Sym::IV)
                  cand.bceAcc.push_back({pc, arrS.id, idxS.id, idxS.val, arrS.fieldOwner, arrS.fieldOff});
                else
                  cand.nullAcc.push_back({pc, arrS.id, arrS.fieldOwner, arrS.fieldOff});
              }
            } else if (op == 0x59) {
              sstk.push_back(sstk.empty() ? Sym{} : sstk.back());
            } else if (op == 0x57 || op == 0xc2 || op == 0xc3) {
              sPop();
            } else if (op == 0x5f && sstk.size() >= 2) {
              std::swap(sstk[sstk.size() - 1], sstk[sstk.size() - 2]);
            } else if ((op >= 0x01 && op <= 0x14) || (op >= 0x15 && op <= 0x2d) || (op == 0xc4 && code[pc + 1] >= 0x15 && code[pc + 1] <= 0x19) || op == 0xbb || op == 0xb2) {
              sstk.push_back({});
            } else if ((op >= 0x36 && op <= 0x4e) || (op == 0xc4 && code[pc + 1] >= 0x36 && code[pc + 1] <= 0x3a) || op == 0xb3) {
              sPop();
            } else if ((op >= 0x60 && op <= 0x73) || (op >= 0x78 && op <= 0x83) || (op >= 0x94 && op <= 0x98)) {
              sPop();
              sPop();
              sstk.push_back({});
            } else if (op == 0xbc || op == 0xbd || op == 0xbe || op == 0xc1 || (op >= 0x85 && op <= 0x93)) {
              sPop();
              sstk.push_back({});
            } else if (op == 0xb5) {
              sPop();
              sPop();
            } else if (op >= 0xb6 && op <= 0xb9) {
              std::string cn, mn, md;
              cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
              std::vector<JType> pty;
              JType rty = JT_VOID;
              parseMethodDesc(md, pty, rty);
              for (size_t k = pty.size() + (op != 0xb8 ? 1 : 0); k--;)
                sPop();
              if (rty != JT_VOID)
                sstk.push_back({});
            } else if (op == 0xba) {
              uint16_t cpIdx = rdU2(code, pc + 1);
              std::string nm, md;
              cls.nameAndType((uint16_t)cls.cp[cpIdx].u2, nm, md);
              std::vector<JType> pty;
              JType rty = JT_VOID;
              parseMethodDesc(md, pty, rty);
              for (size_t k = pty.size(); k--;)
                sPop();
              if (rty != JT_VOID)
                sstk.push_back({});
            } else if (op == 0xc5) {
              for (uint8_t k = code[pc + 3]; k--;)
                sPop();
              sstk.push_back({});
            } else if (op == 0x00 || (op >= 0x74 && op <= 0x77) || op == 0x84 || op == 0xc0 || (op == 0xc4 && code[pc + 1] == 0x84)) {
            } else {
              sstk.clear();
            }
            pc = nxt;
          }
        }
        allCountedLoops.push_back(cand);
        if (!cand.bceAcc.empty() || !cand.nullAcc.empty())
          bceLoops.push_back(std::move(cand));
      }

      // 3d. General Outer-Loop Lockstep SIMD Vectorizer analysis (pure nested loops, optional early exit).
      if (simdF64Lanes >= 2 && allCountedLoops.size() >= 2) {
        auto readDstore = [&](size_t pc) -> int32_t {
          uint8_t op = code[pc];
          if (op == 0x39)
            return code[pc + 1];
          if (op >= 0x47 && op <= 0x4a)
            return (int32_t)(op - 0x47);
          if (op == 0xc4 && code[pc + 1] == 0x39)
            return rdU2(code, pc + 2);
          return -1;
        };
        auto readIstore = [&](size_t pc) -> int32_t {
          uint8_t op = code[pc];
          if (op == 0x36)
            return code[pc + 1];
          if (op >= 0x3b && op <= 0x3e)
            return (int32_t)(op - 0x3b);
          if (op == 0xc4 && code[pc + 1] == 0x36)
            return rdU2(code, pc + 2);
          return -1;
        };
        auto isPureInlineHelper = [&](const JMethod* hm) -> bool {
          if (!hm || !hm->isStatic || hm->code.empty() || hm->code.size() > 64 || !hm->exHandlers.empty())
            return false;
          if (hm->ret != JT_DOUBLE && hm->ret != JT_INT)
            return false;
          for (JType pt : hm->params)
            if (pt != JT_INT && pt != JT_DOUBLE)
              return false;
          const uint8_t* hc = hm->code.data();
          for (size_t p = 0, hl = hm->code.size(); p < hl;) {
            uint8_t op = hc[p];
            // Single straight-line basic block with pure int/double arithmetic and return.
            if ((op >= 0x99 && op <= 0xab) || (op >= 0xb2 && op <= 0xc9) || op == 0xbf)
              return false;
            p += instrLen(hc, p);
          }
          return true;
        };

        for (size_t oi = 0; oi < allCountedLoops.size(); oi++) {
          const BceLoop& O = allCountedLoops[oi];
          if (O.isTwoPtr || O.isDown || O.hasStepLoc || O.stepConst != 1 || O.body.size() > 24)
            continue;
          // Find unique inner counted loop strictly nested in O.
          int innerFound = -1;
          int innerCount = 0;
          for (size_t ii = 0; ii < allCountedLoops.size(); ii++) {
            if (ii == oi)
              continue;
            const BceLoop& I = allCountedLoops[ii];
            if (O.inLoop[I.hdr] && I.body.size() < O.body.size()) {
              innerCount++;
              innerFound = (int)ii;
            }
          }
          if (innerCount != 1 || innerFound < 0)
            continue;
          const BceLoop& I = allCountedLoops[(size_t)innerFound];
          if (I.isTwoPtr || I.isDown || I.ivLoc == O.ivLoc || I.hasStepLoc || I.stepConst <= 0)
            continue;
          // Ensure inner bound is invariant in O.
          auto locWrittenIn = [&](const std::vector<size_t>& blks) {
            std::vector<uint8_t> w(m.maxLocals + 2, 0);
            for (size_t b : blks) {
              for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc; pc += instrLen(code, pc)) {
                uint8_t op = code[pc];
                int32_t wl = -1;
                if (op >= 0x36 && op <= 0x4e)
                  wl = op <= 0x3a ? code[pc + 1] : (int32_t)((op - 0x3b) & 3);
                else if (op == 0x84)
                  wl = code[pc + 1];
                else if (op == 0xc4 && (code[pc + 1] == 0x84 || (code[pc + 1] >= 0x36 && code[pc + 1] <= 0x3a)))
                  wl = rdU2(code, pc + 2);
                if (wl >= 0 && (size_t)wl < w.size())
                  w[(size_t)wl] = 1;
              }
            }
            return w;
          };
          std::vector<uint8_t> oWritten = locWrittenIn(O.body);
          if ((I.bound.kind == BoundExpr::LOC || I.bound.kind == BoundExpr::ARRLEN) &&
              (I.bound.loc < 0 || (size_t)I.bound.loc >= oWritten.size() || oWritten[(size_t)I.bound.loc]))
            continue;

          // Find O's body entry (successor of O.hdr inside O) and straight-line preBlks leading to I.hdr.
          size_t oBodyEntry = ~size_t(0);
          for (size_t s : cfgSucc[O.hdr])
            if (O.inLoop[s] && s != O.hdr)
              oBodyEntry = s;
          if (oBodyEntry == ~size_t(0))
            continue;
          SimdOuterLoop S;
          S.outerIdx = oi;
          S.innerIdx = (size_t)innerFound;
          {
            size_t curB = oBodyEntry;
            bool preOk = true;
            std::vector<uint8_t> seen(nBlk, 0);
            while (curB != I.hdr) {
              if (!O.inLoop[curB] || I.inLoop[curB] || curB == O.hdr || seen[curB] || S.preBlks.size() >= 3) {
                preOk = false;
                break;
              }
              seen[curB] = 1;
              S.preBlks.push_back(curB);
              if (cfgSucc[curB].size() != 1) {
                preOk = false;
                break;
              }
              curB = cfgSucc[curB][0];
            }
            if (!preOk || S.preBlks.empty())
              continue;
          }

          // Find I's body entry and exit target.
          size_t iBodyEntry = ~size_t(0), iExit = ~size_t(0);
          for (size_t s : cfgSucc[I.hdr])
            if (I.inLoop[s] && s != I.hdr)
              iBodyEntry = s;
            else if (!I.inLoop[s])
              iExit = s;
          if (iBodyEntry == ~size_t(0) || iExit == ~size_t(0) || !O.inLoop[iExit] || I.inLoop[iExit])
            continue;
          S.iExit = iExit;

          // Match inner body shape: Shape A (straight-line) or Shape B (single FP early exit).
          bool innerShapeOk = false;
          if (I.body.size() == 2 && cfgSucc[iBodyEntry].size() == 1 && cfgSucc[iBodyEntry][0] == I.hdr) {
            // Shape A: hdr -> iBodyEntry -> hdr
            S.iBodyBlks.push_back(iBodyEntry);
            S.hasEarlyExit = false;
            innerShapeOk = true;
          } else {
            // Shape B: iBodyEntry ends with dcmpl/dcmpg + if{lt,le,gt,ge} -> (bBreak -> iExit, bCont -> I.hdr)
            std::vector<size_t> bpcs;
            for (size_t pc = blkPc[iBodyEntry], endPc = iBodyEntry + 1 < nBlk ? blkPc[iBodyEntry + 1] : len; pc < endPc; pc += instrLen(code, pc))
              bpcs.push_back(pc);
            if (bpcs.size() >= 2 && (code[bpcs[bpcs.size() - 2]] == 0x97 || code[bpcs[bpcs.size() - 2]] == 0x98)) {
              size_t brPc = bpcs.back();
              uint8_t brOp = code[brPc];
              if (brOp >= 0x9b && brOp <= 0x9e) {
                size_t tb = (size_t)pcToBlk[(size_t)((intptr_t)brPc + rdS2(code, brPc + 1))];
                size_t fb = (size_t)pcToBlk[brPc + 3];
                auto isContBlk = [&](size_t b) -> bool {
                  if (!I.inLoop[b] || b == I.hdr || b == iBodyEntry)
                    return false;
                  if (cfgSucc[b].size() != 1 || cfgSucc[b][0] != I.hdr)
                    return false;
                  for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc; pc += instrLen(code, pc)) {
                    uint8_t op = code[pc];
                    if (op == 0x84 && code[pc + 1] == (uint8_t)I.ivLoc)
                      continue;
                    if (op == 0xc4 && code[pc + 1] == 0x84 && rdU2(code, pc + 2) == (uint16_t)I.ivLoc)
                      continue;
                    if (op == 0xa7 || op == 0xc8)
                      continue;
                    return false;
                  }
                  return true;
                };
                auto checkBreakBlk = [&](size_t b, int32_t& fLoc, int32_t& fVal) -> bool {
                  if (b == iExit) {
                    fLoc = -1;
                    return true;
                  }
                  if (!O.inLoop[b] || I.inLoop[b] || b == O.hdr)
                    return false;
                  if (cfgSucc[b].size() != 1 || cfgSucc[b][0] != iExit)
                    return false;
                  std::vector<size_t> kpcs;
                  for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc; pc += instrLen(code, pc))
                    kpcs.push_back(pc);
                  // Expect: iconst/bipush; istore flagLoc; [goto iExit]
                  size_t nInst = kpcs.size();
                  if (nInst >= 1 && (code[kpcs.back()] == 0xa7 || code[kpcs.back()] == 0xc8))
                    nInst--;
                  if (nInst == 2) {
                    int64_t cv = 0;
                    int32_t fl = readIstore(kpcs[1]);
                    if (readIconst(kpcs[0], cv) && fl >= 0) {
                      fLoc = fl;
                      fVal = (int32_t)cv;
                      return true;
                    }
                  }
                  return false;
                };
                int32_t fl = -1, fv = 1;
                if (isContBlk(tb) && checkBreakBlk(fb, fl, fv) && I.body.size() == 3) {
                  S.hasEarlyExit = true;
                  S.breakOnTaken = false;
                  S.cmpOp = code[bpcs[bpcs.size() - 2]];
                  S.brOp = brOp;
                  S.iCmpBlk = iBodyEntry;
                  S.iBodyBlks.push_back(iBodyEntry);
                  S.iBreakBlk = fb;
                  S.iContBlk = tb;
                  S.flagLoc = fl;
                  S.flagExitVal = fv;
                  innerShapeOk = true;
                } else if (isContBlk(fb) && checkBreakBlk(tb, fl, fv) && I.body.size() == 3) {
                  S.hasEarlyExit = true;
                  S.breakOnTaken = true;
                  S.cmpOp = code[bpcs[bpcs.size() - 2]];
                  S.brOp = brOp;
                  S.iCmpBlk = iBodyEntry;
                  S.iBodyBlks.push_back(iBodyEntry);
                  S.iBreakBlk = tb;
                  S.iContBlk = fb;
                  S.flagLoc = fl;
                  S.flagExitVal = fv;
                  innerShapeOk = true;
                }
              }
            }
          }
          if (!innerShapeOk)
            continue;

          // Collect postBlks (all blocks in O.body not in {O.hdr} U preBlks U I.body U {iBreakBlk}).
          std::vector<uint8_t> isPreOrInner(nBlk, 0);
          isPreOrInner[O.hdr] = 1;
          for (size_t b : S.preBlks)
            isPreOrInner[b] = 1;
          for (size_t b : I.body)
            isPreOrInner[b] = 1;
          if (S.hasEarlyExit && S.iBreakBlk < nBlk && S.iBreakBlk != iExit)
            isPreOrInner[S.iBreakBlk] = 1;
          bool postOk = true;
          for (size_t b : O.body) {
            if (!isPreOrInner[b]) {
              S.postBlks.push_back(b);
              for (size_t s : cfgSucc[b])
                if (isPreOrInner[s] && s != O.hdr)
                  postOk = false;
            }
          }
          if (!postOk || S.postBlks.empty() || isPreOrInner[iExit])
            continue;

          // Collect locals read/written in preBlks+iBody and postBlks.
          std::vector<size_t> preAndInner = S.preBlks;
          for (size_t b : S.iBodyBlks)
            preAndInner.push_back(b);
          std::vector<uint8_t> piWritten = locWrittenIn(preAndInner);
          if (S.flagLoc >= 0 && (size_t)S.flagLoc < piWritten.size())
            piWritten[(size_t)S.flagLoc] = 1;
          std::vector<uint8_t> postWritten = locWrittenIn(S.postBlks);
          postWritten[(size_t)O.ivLoc] = 0;  // outer IV is advanced by lane
          // Check locals read in preBlks+iBody vs written in postBlks, and live-out locals read outside preBlks+iBody.
          auto collectReads = [&](const std::vector<size_t>& blks) {
            std::vector<uint8_t> r(m.maxLocals + 2, 0);
            for (size_t b : blks) {
              for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc; pc += instrLen(code, pc)) {
                uint8_t op = code[pc];
                int32_t rl = -1;
                if (op >= 0x15 && op <= 0x2d)
                  rl = op <= 0x19 ? code[pc + 1] : (int32_t)((op - 0x1a) & 3);
                else if (op == 0x84)
                  rl = code[pc + 1];
                else if (op == 0xc4 && (code[pc + 1] == 0x84 || (code[pc + 1] >= 0x15 && code[pc + 1] <= 0x19)))
                  rl = rdU2(code, pc + 2);
                if (rl >= 0 && (size_t)rl < r.size())
                  r[(size_t)rl] = 1;
              }
            }
            return r;
          };
          std::vector<uint8_t> piRead = collectReads(preAndInner);
          bool conflict = false;
          for (size_t l = 0; l < postWritten.size(); l++)
            if (postWritten[l] && piRead[l])
              conflict = true;
          if (conflict)
            continue;

          // Collect all blocks outside preBlks U I.body (to find live-out locals conservatively).
          std::vector<size_t> outsidePi;
          for (size_t b = 0; b < nBlk; b++)
            if (visited[b] && !isPreOrInner[b])
              outsidePi.push_back(b);
          std::vector<uint8_t> liveOutRead = collectReads(outsidePi);
          if ((size_t)I.ivLoc < liveOutRead.size() && liveOutRead[(size_t)I.ivLoc])
            continue;

          // Inspect postBlks for memory writes (to check aliasing with any arrays read in iBody) & postBceAcc.
          bool postHasUnknownWrite = false;
          for (const BceAccess& a : O.bceAcc)
            if (!a.fieldOwner)
              for (size_t pb : S.postBlks) {
                size_t pEnd = pb + 1 < nBlk ? blkPc[pb + 1] : len;
                if (a.pc >= blkPc[pb] && a.pc < pEnd)
                  S.postBceAcc.push_back(a);
              }
          for (size_t pb : S.postBlks) {
            size_t pEnd = pb + 1 < nBlk ? blkPc[pb + 1] : len;
            for (size_t pc = blkPc[pb]; pc < pEnd; pc += instrLen(code, pc)) {
              uint8_t op = code[pc];
              if (op == 0xb3 || op == 0xb5 || (op >= 0xb6 && op <= 0xba))
                postHasUnknownWrite = true;
              else if (op >= 0x4f && op <= 0x56) {
                bool foundArr = false;
                for (const BceAccess& a : S.postBceAcc)
                  if (a.pc == pc) {
                    S.postWriteArrs.push_back(a.arrLoc);
                    foundArr = true;
                  }
                if (!foundArr)
                  postHasUnknownWrite = true;
              }
            }
          }

          // Dry-run symbolic vectorizability check over preBlks and iBody (2 passes for fixed point of vecDLocs).
          struct DryV {
            enum K : uint8_t { UNK,
                               INT,
                               DBL,
                               ARR,
                               VEC_D,
                               VEC_I } k = UNK;
            int32_t loc = -1;  // for ARR / K_LOC / base
            int64_t cval = 0;  // for CONST INT
            bool hasConst = false;
            int32_t tagBase = -1;  // symbolic base id for consecutive-int parity check
            int64_t tagOff = 0;
            bool isEven = false;
          };
          std::vector<uint8_t> isVecDLoc(m.maxLocals + 2, 0);
          std::vector<uint8_t> isDblInit(m.maxLocals + 2, 0);
          bool dryOk = true;
          bool sawVecOpInInner = false;
          bool flagInitFound = (S.flagLoc < 0);
          int32_t nextTag = 1;

          auto dryRunSeq = [&](auto&& self, const JClass& curCls, const uint8_t* bc, size_t startPc, size_t endPc,
                               std::vector<DryV>& locMap, bool inInner, int inlDepth, DryV* retOut) -> bool {
            std::vector<DryV> dstk;
            auto dPop = [&]() -> DryV {
              if (dstk.empty())
                return {};
              DryV v = dstk.back();
              dstk.pop_back();
              return v;
            };
            for (size_t pc = startPc; pc < endPc;) {
              uint8_t op = bc[pc];
              size_t nxt = pc + instrLen(bc, pc);
              if (op == 0x00) {
              } else if (op >= 0x02 && op <= 0x08) {
                int64_t cv = (int32_t)op - 3;
                dstk.push_back({DryV::INT, -1, cv, true, -1, 0, (cv & 1) == 0});
              } else if (op == 0x0e || op == 0x0f) {
                dstk.push_back({DryV::DBL});
              } else if (op == 0x10 || op == 0x11) {
                int64_t cv = op == 0x10 ? (int8_t)bc[pc + 1] : rdS2(bc, pc + 1);
                dstk.push_back({DryV::INT, -1, cv, true, -1, 0, (cv & 1) == 0});
              } else if (op >= 0x12 && op <= 0x14) {
                uint16_t ci = op == 0x12 ? bc[pc + 1] : rdU2(bc, pc + 1);
                if (ci >= curCls.cp.size())
                  return false;
                uint8_t tg = curCls.cp[ci].tag;
                if (tg == CP_Integer) {
                  int64_t cv = (int32_t)curCls.cp[ci].i64;
                  dstk.push_back({DryV::INT, -1, cv, true, -1, 0, (cv & 1) == 0});
                } else if (tg == CP_Double) {
                  dstk.push_back({DryV::DBL});
                } else
                  return false;
              } else if (op == 0x15 || (op >= 0x1a && op <= 0x1d) || (op == 0xc4 && bc[pc + 1] == 0x15)) {
                size_t l = op == 0x15 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x1a));
                if (l >= locMap.size())
                  return false;
                if (inlDepth == 0 && (int32_t)l == O.ivLoc)
                  dstk.push_back({DryV::VEC_I, O.ivLoc, 0, false, nextTag++, 0, false});
                else if (inlDepth == 0 && (int32_t)l == I.ivLoc)
                  dstk.push_back({DryV::INT, I.ivLoc, 0, false, nextTag++, 0, false});
                else if (inlDepth == 0 && !oWritten[l])
                  dstk.push_back({DryV::INT, (int32_t)l, 0, false, nextTag++, 0, false});
                else if (locMap[l].k == DryV::INT || locMap[l].k == DryV::VEC_I)
                  dstk.push_back(locMap[l]);
                else
                  return false;
              } else if (op == 0x18 || (op >= 0x26 && op <= 0x29) || (op == 0xc4 && bc[pc + 1] == 0x18)) {
                size_t l = op == 0x18 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x26));
                if (l >= locMap.size())
                  return false;
                if (inlDepth == 0 && isVecDLoc[l])
                  dstk.push_back({DryV::VEC_D});
                else if (inlDepth == 0 && !oWritten[l])
                  dstk.push_back({DryV::DBL});
                else if (locMap[l].k == DryV::DBL || locMap[l].k == DryV::VEC_D)
                  dstk.push_back(locMap[l]);
                else
                  return false;
              } else if (op == 0x19 || (op >= 0x2a && op <= 0x2d) || (op == 0xc4 && bc[pc + 1] == 0x19)) {
                size_t l = op == 0x19 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x2a));
                if (inlDepth != 0 || l >= oWritten.size() || oWritten[l])
                  return false;
                dstk.push_back({DryV::ARR, (int32_t)l});
              } else if (op == 0x36 || (op >= 0x3b && op <= 0x3e) || (op == 0xc4 && bc[pc + 1] == 0x36)) {
                size_t l = op == 0x36 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x3b));
                DryV v = dPop();
                if (l >= locMap.size())
                  return false;
                if (inlDepth == 0 && !inInner && (int32_t)l == I.ivLoc) {
                  if (v.k != DryV::INT)
                    return false;
                  if (v.hasConst) {
                    S.kInit.kind = BoundExpr::CONST;
                    S.kInit.delta = v.cval;
                  } else if (v.loc >= 0 && (size_t)v.loc < oWritten.size() && !oWritten[(size_t)v.loc]) {
                    S.kInit.kind = BoundExpr::LOC;
                    S.kInit.loc = v.loc;
                    S.kInit.delta = 0;
                  } else
                    return false;
                  locMap[l] = v;
                } else if (inlDepth == 0 && !inInner && (int32_t)l == S.flagLoc) {
                  if (v.k != DryV::INT || !v.hasConst)
                    return false;
                  S.flagInitVal = (int32_t)v.cval;
                  flagInitFound = true;
                  locMap[l] = v;
                } else if (inlDepth > 0 || !liveOutRead[l]) {
                  if (v.k != DryV::INT && v.k != DryV::VEC_I)
                    return false;
                  if (v.tagBase < 0)
                    v.tagBase = nextTag++;
                  locMap[l] = v;
                } else
                  return false;
              } else if (op == 0x39 || (op >= 0x47 && op <= 0x4a) || (op == 0xc4 && bc[pc + 1] == 0x39)) {
                size_t l = op == 0x39 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x47));
                DryV v = dPop();
                if (l >= locMap.size() || (v.k != DryV::DBL && v.k != DryV::VEC_D))
                  return false;
                if (inlDepth == 0) {
                  if (!inInner)
                    isDblInit[l] = 1;
                  if (v.k == DryV::VEC_D)
                    isVecDLoc[l] = 1;
                }
                locMap[l] = v;
              } else if (op == 0x31) {
                // daload: only uniform invariant double[] indexed by I.ivLoc inside inner loop!
                DryV idxV = dPop(), arrV = dPop();
                if (!inInner || inlDepth != 0 || arrV.k != DryV::ARR || idxV.k != DryV::INT || idxV.loc != I.ivLoc)
                  return false;
                if (postHasUnknownWrite)
                  return false;
                bool dup = false;
                for (int32_t a : S.innerReadArrs)
                  if (a == arrV.loc)
                    dup = true;
                if (!dup)
                  S.innerReadArrs.push_back(arrV.loc);
                dstk.push_back({DryV::DBL});
              } else if (op == 0x59) {
                if (dstk.empty())
                  return false;
                dstk.push_back(dstk.back());
              } else if (op == 0x57) {
                dPop();
              } else if (op == 0x5f && dstk.size() >= 2) {
                std::swap(dstk[dstk.size() - 1], dstk[dstk.size() - 2]);
              } else if (op == 0x63 || op == 0x67 || op == 0x6b || op == 0x6f) {
                // dadd, dsub, dmul, ddiv
                DryV b = dPop(), a = dPop();
                if ((a.k != DryV::DBL && a.k != DryV::VEC_D) || (b.k != DryV::DBL && b.k != DryV::VEC_D))
                  return false;
                bool isV = (a.k == DryV::VEC_D || b.k == DryV::VEC_D);
                if (inInner && isV)
                  sawVecOpInInner = true;
                dstk.push_back({isV ? DryV::VEC_D : DryV::DBL});
              } else if (op == 0x77) {
                DryV a = dPop();
                if (a.k != DryV::DBL && a.k != DryV::VEC_D)
                  return false;
                dstk.push_back(a);
              } else if (op == 0x60 || op == 0x64 || op == 0x68 || op == 0x6c) {
                // iadd, isub, imul, idiv
                DryV b = dPop(), a = dPop();
                if ((a.k != DryV::INT && a.k != DryV::VEC_I) || (b.k != DryV::INT && b.k != DryV::VEC_I))
                  return false;
                bool isV = (a.k == DryV::VEC_I || b.k == DryV::VEC_I);
                if (isV) {
                  if (a.loc == I.ivLoc || b.loc == I.ivLoc)
                    S.innerUsesKAsF64 = true;
                  S.needsIntRangeGuard = true;
                  if (inInner)
                    sawVecOpInInner = true;
                }
                DryV res;
                res.k = isV ? DryV::VEC_I : DryV::INT;
                if (op == 0x60 || op == 0x64) {
                  if (a.hasConst && b.hasConst) {
                    res.hasConst = true;
                    res.cval = op == 0x60 ? a.cval + b.cval : a.cval - b.cval;
                    res.isEven = (res.cval & 1) == 0;
                  } else if (b.hasConst && a.tagBase > 0) {
                    res.tagBase = a.tagBase;
                    res.tagOff = a.tagOff + (op == 0x60 ? b.cval : -b.cval);
                    res.isEven = a.isEven && ((b.cval & 1) == 0);
                  } else if (op == 0x60 && a.hasConst && b.tagBase > 0) {
                    res.tagBase = b.tagBase;
                    res.tagOff = b.tagOff + a.cval;
                    res.isEven = b.isEven && ((a.cval & 1) == 0);
                  } else {
                    res.tagBase = nextTag++;
                    res.isEven = a.isEven && b.isEven;
                  }
                } else if (op == 0x68) {
                  if (isV)
                    S.needsMulRangeGuard = true;
                  bool consec = (a.tagBase > 0 && a.tagBase == b.tagBase && std::abs(a.tagOff - b.tagOff) == 1);
                  res.isEven = a.isEven || b.isEven || consec;
                  res.tagBase = nextTag++;
                } else {
                  // idiv: allow division by constant 2 on proven-even expression!
                  if (isV && !(b.hasConst && b.cval == 2 && a.isEven))
                    return false;
                  if (!isV && !(b.hasConst && b.cval != 0))
                    return false;
                  res.tagBase = nextTag++;
                }
                dstk.push_back(res);
              } else if (op == 0x74) {
                DryV a = dPop();
                if (a.k != DryV::INT && a.k != DryV::VEC_I)
                  return false;
                if (a.k == DryV::VEC_I)
                  S.needsIntRangeGuard = true;
                dstk.push_back({a.k, -1, -a.cval, a.hasConst, nextTag++, 0, a.isEven});
              } else if (op == 0x87) {
                // i2d
                DryV a = dPop();
                if (a.k == DryV::VEC_I) {
                  if (inInner)
                    sawVecOpInInner = true;
                  dstk.push_back({DryV::VEC_D});
                } else if (a.k == DryV::INT) {
                  dstk.push_back({DryV::DBL});
                } else
                  return false;
              } else if (op == 0x84 && inlDepth == 0 && inInner && code[pc + 1] == (uint8_t)I.ivLoc) {
                // Inner IV increment at end of Shape A body.
              } else if (op == 0xa7 && inlDepth == 0 && inInner && nxt == endPc) {
              } else if ((op == 0x97 || op == 0x98) && inlDepth == 0 && inInner && S.hasEarlyExit) {
                DryV b = dPop(), a = dPop();
                if ((a.k != DryV::DBL && a.k != DryV::VEC_D) || (b.k != DryV::DBL && b.k != DryV::VEC_D))
                  return false;
                if (a.k == DryV::VEC_D || b.k == DryV::VEC_D)
                  sawVecOpInInner = true;
                dstk.push_back({DryV::INT});
              } else if (op >= 0x9b && op <= 0x9e && inlDepth == 0 && inInner && S.hasEarlyExit && nxt == endPc) {
                dPop();
              } else if (op == 0xb8 && inlDepth < 2) {
                std::string cn, mn, md;
                curCls.memberRef(rdU2(bc, pc + 1), cn, mn, md);
                if ((cn == "java/lang/Math" || cn == "java/lang/StrictMath") && (mn == "sqrt" || mn == "abs") && md == "(D)D") {
                  DryV a = dPop();
                  if (a.k != DryV::DBL && a.k != DryV::VEC_D)
                    return false;
                  if (inInner && a.k == DryV::VEC_D)
                    sawVecOpInInner = true;
                  dstk.push_back(a);
                } else {
                  JClass* hc = rt.resolveClass(cn);
                  JMethod* hm = hc ? rt.findMethod(hc, mn, md) : nullptr;
                  if (!isPureInlineHelper(hm))
                    return false;
                  std::vector<DryV> hLocs(hm->maxLocals + 2);
                  std::vector<DryV> hArgs(hm->params.size());
                  for (size_t k = hArgs.size(); k--;)
                    hArgs[k] = dPop();
                  size_t sl = 0;
                  for (size_t k = 0; k < hm->params.size(); k++) {
                    hLocs[sl] = hArgs[k];
                    sl += isCat2(hm->params[k]) ? 2 : 1;
                  }
                  DryV hRet;
                  if (!self(self, *hm->owner, hm->code.data(), 0, hm->code.size(), hLocs, inInner, inlDepth + 1, &hRet))
                    return false;
                  dstk.push_back(hRet);
                }
              } else if ((op == 0xaf || op == 0xac) && inlDepth > 0) {
                if (retOut)
                  *retOut = dPop();
                return true;
              } else {
                return false;
              }
              pc = nxt;
            }
            return inlDepth == 0;
          };

          std::vector<uint8_t> writtenInInnerD(m.maxLocals + 2, 0);
          for (size_t b : S.iBodyBlks)
            for (size_t pc = blkPc[b], endPc = b + 1 < nBlk ? blkPc[b + 1] : len; pc < endPc; pc += instrLen(code, pc)) {
              int32_t dl = readDstore(pc);
              if (dl >= 0 && (size_t)dl < writtenInInnerD.size())
                writtenInInnerD[(size_t)dl] = 1;
            }

          for (int pass = 0; pass < 2 && dryOk; pass++) {
            std::vector<DryV> locMap(m.maxLocals + 2);
            S.innerReadArrs.clear();
            sawVecOpInInner = false;
            for (size_t pb : S.preBlks) {
              size_t endPc = pb + 1 < nBlk ? blkPc[pb + 1] : len;
              if (!dryRunSeq(dryRunSeq, cls, code, blkPc[pb], endPc, locMap, false, 0, nullptr)) {
                dryOk = false;
                break;
              }
            }
            if (!dryOk)
              break;
            // Mark loop-carried double locals as vector on pass 1 if promoted in pass 0.
            for (size_t l = 0; l < isVecDLoc.size(); l++)
              if (isVecDLoc[l])
                locMap[l] = {DryV::VEC_D};
            for (size_t ib : S.iBodyBlks) {
              size_t endPc = ib + 1 < nBlk ? blkPc[ib + 1] : len;
              if (!dryRunSeq(dryRunSeq, cls, code, blkPc[ib], endPc, locMap, true, 0, nullptr)) {
                dryOk = false;
                break;
              }
            }
          }
          if (!dryOk || !sawVecOpInInner || !flagInitFound || S.kInit.kind == BoundExpr::NONE)
            continue;

          // Verify every live-out local from preBlks+iBody is either flagLoc or a vector double local.
          bool liveOk = true;
          for (size_t l = 0; l < piWritten.size(); l++) {
            if (!piWritten[l] || (int32_t)l == I.ivLoc || (int32_t)l == S.flagLoc)
              continue;
            if (liveOutRead[l]) {
              if (!isVecDLoc[l]) {
                liveOk = false;
                break;
              }
              S.liveOutDLocs.push_back((int32_t)l);
            }
          }
          if (!liveOk)
            continue;
          if (!S.hasEarlyExit && S.liveOutDLocs.empty())
            continue;
          for (size_t l = 0; l < isVecDLoc.size(); l++)
            if (isVecDLoc[l] && isDblInit[l] && writtenInInnerD[l])
              S.vecDLocs.push_back((int32_t)l);

          simdLoops.push_back(std::move(S));
        }
      }
    }

    // Shared BCE preheader guard helpers (used by upward, downward, two-pointer, and SIMD epilogue guards).
    struct ArrReq {
      int32_t arrLoc;
      JClass* fieldOwner = nullptr;
      uint32_t fieldOff = 0;
      bool hasBce = false;
      int64_t minOff = INT64_MAX, maxOff = INT64_MIN;
    };
    auto checkGuard = [&](Block*& cur, Block* slowHdr, Inst* cond) {
      Block* next = f->newBlock(nullptr);
      vmEmitCondBrProb(f, cur, cond, next, slowHdr, VM_PROB_LIKELY);
      cur = next;
    };
    auto emitLoadArrChecked = [&](Block*& cur, Block* slowHdr, int32_t arrLoc, JClass* fieldOwner, uint32_t fieldOff) -> Inst* {
      Inst* v = loadFrom(cur, locSlot[(size_t)arrLoc * 3], IT_W);
      if ((size_t)arrLoc >= locAlwaysNonNull.size() || !locAlwaysNonNull[(size_t)arrLoc]) {
        Inst* nn = f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, 0, IT_W));
        nn->ptr = true;
        checkGuard(cur, slowHdr, nn);
      }
      if (fieldOwner) {
        Inst* fp = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, (i64)fieldOff, IT_W));
        Inst* fv = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, fp);
        fv->size = 8;
        fv->tc = fieldTbaa(fieldOwner, fieldOff, false);
        Inst* nn = f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, fv, f->emitConstEnd(cur, 0, IT_W));
        nn->ptr = true;
        checkGuard(cur, slowHdr, nn);
        return fv;
      }
      return v;
    };
    auto emitBoundVal = [&](Block*& cur, Block* slowHdr, const BoundExpr& be) -> Inst* {
      if (be.kind == BoundExpr::CONST)
        return f->emitConstEnd(cur, be.delta, IT_W);
      if (be.kind == BoundExpr::LOC) {
        Inst* v = loadFrom(cur, locSlot[(size_t)be.loc * 3], IT_W);
        return be.delta ? f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, be.delta, IT_W)) : v;
      }
      Inst* ba = emitLoadArrChecked(cur, slowHdr, be.loc, be.kind == BoundExpr::FIELD_ARRLEN ? be.fieldOwner : nullptr, be.fieldOff);
      Inst* bl = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                            f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ba, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
      bl->size = 4;
      bl->sign = true;
      bl->tc = kTcArrLen;
      return be.delta ? f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, bl, f->emitConstEnd(cur, be.delta, IT_W)) : bl;
    };
    auto emitArrRangeGuards = [&](Block*& cur, Block* slowHdr, const std::vector<ArrReq>& reqs, Inst* loBase, Inst* hiBase) {
      for (const ArrReq& r : reqs) {
        Inst* arrV = emitLoadArrChecked(cur, slowHdr, r.arrLoc, r.fieldOwner, r.fieldOff);
        if (r.hasBce) {
          Inst* alen = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                  f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arrV, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
          alen->size = 4;
          alen->sign = false;
          alen->tc = kTcArrLen;
          Inst* lo = r.minOff ? f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, loBase, f->emitConstEnd(cur, r.minOff, IT_W)) : loBase;
          Inst* hi = r.maxOff ? f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, hiBase, f->emitConstEnd(cur, r.maxOff, IT_W)) : hiBase;
          checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(cur, 0, IT_W), lo));
          checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, hi, alen));
        }
      }
    };
    auto emitBceGuard = [&](const BceLoop& L, Block* fastHdr, Block* slowHdr) -> Block* {
      Block* g = f->newBlock(nullptr);
      Block* cur = g;
      std::vector<ArrReq> reqs;
      auto getReq = [&](int32_t arrLoc, JClass* fo, uint32_t foff) -> ArrReq& {
        for (ArrReq& r : reqs)
          if (r.arrLoc == arrLoc && r.fieldOwner == fo && r.fieldOff == foff)
            return r;
        reqs.push_back({arrLoc, fo, foff, false, INT64_MAX, INT64_MIN});
        return reqs.back();
      };
      for (const BceAccess& a : L.bceAcc) {
        ArrReq& r = getReq(a.arrLoc, a.fieldOwner, a.fieldOff);
        r.hasBce = true;
        r.minOff = std::min(r.minOff, a.off);
        r.maxOff = std::max(r.maxOff, a.off);
      }
      for (const NullAccess& na : L.nullAcc)
        getReq(na.arrLoc, na.fieldOwner, na.fieldOff);

      Inst *loBase = nullptr, *hiBase = nullptr;
      if (!L.isTwoPtr) {
        Inst* ivInit = loadFrom(cur, locSlot[(size_t)L.ivLoc * 3], IT_W);
        Inst* boundV = emitBoundVal(cur, slowHdr, L.bound);
        if (!L.isDown) {
          Inst* boundIncl = L.isLe ? boundV : f->emitEnd(cur, Op::Sub, IT_W, IRFunc::zeroLoc, boundV, f->emitConstEnd(cur, 1, IT_W));
          Inst* stepV = L.hasStepLoc ? loadFrom(cur, locSlot[(size_t)L.stepLoc * 3], IT_W) : f->emitConstEnd(cur, L.stepConst, IT_W);
          if (L.hasStepLoc)
            checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(cur, 0, IT_W), stepV));
          checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, ivInit, boundIncl));
          checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, boundIncl, stepV), f->emitConstEnd(cur, 0x7fffffffLL, IT_W)));
          loBase = ivInit;
          hiBase = boundIncl;
        } else {
          Inst* boundIncl = L.isLe ? boundV : f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, boundV, f->emitConstEnd(cur, 1, IT_W));
          checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, boundIncl, ivInit));
          checkGuard(cur, slowHdr, f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(cur, -0x80000000LL, IT_W), f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, boundIncl, f->emitConstEnd(cur, L.stepConst, IT_W))));
          loBase = boundIncl;
          hiBase = ivInit;
        }
      } else {
        loBase = loadFrom(cur, locSlot[(size_t)L.ivLoc * 3], IT_W);
        hiBase = loadFrom(cur, locSlot[(size_t)L.iv2Loc * 3], IT_W);
        checkGuard(cur, slowHdr, f->emitEnd(cur, L.isLe ? Op::LeS : Op::LtS, IT_W, IRFunc::zeroLoc, loBase, hiBase));
      }
      emitArrRangeGuards(cur, slowHdr, reqs, loBase, hiBase);
      irEmitBr(f, cur, fastHdr, IRFunc::zeroLoc);
      return g;
    };

    // 4. Lower every reachable bytecode block to RIR (with recursive loop-versioning BCE).
    struct SVal {
      Inst* v;
      JType ty;
    };
    auto lowerOneBlock = [&](size_t bi, Block* startBlk, const std::vector<Block*>& tgtMap,
                             const std::vector<uint8_t>& bcePc, const std::vector<uint8_t>& nullFreePc,
                             const std::vector<uint8_t>& noSextPc) -> bool {
      Block* cur = startBlk;
      Block* blkCatch = hasTry ? getCatchDispatch(blkHandlers[bi]) : nullptr;
      size_t curPc = blkPc[bi];
      std::unordered_set<Inst*> blkNonNull;
      std::vector<SVal> stk;
      for (size_t s = 0; s < entryStk[bi].size(); s++) {
        JType t = entryStk[bi][s];
        u8 ty = toIRType(t);
        stk.push_back({loadFrom(cur, stkSlot[s * 3 + (size_t)irKind(ty)], ty), t});
      }
      auto pop = [&]() {
        SVal v = stk.back();
        stk.pop_back();
        return v;
      };
      auto spill = [&](Block* b) {
        for (size_t s = 0; s < stk.size(); s++)
          storeTo(b, stkSlot[s * 3 + (size_t)irKind(stk[s].v->ty)], stk[s].v);
      };
      auto emitCheckPendExc = [&](Block*& b) {
        if (!blkCatch)
          return;
        Inst* pendAddr = loadFrom(b, pendExcSlot, IT_W);
        Inst* exc = f->emitEnd(b, Op::Load, IT_W, IRFunc::zeroLoc, pendAddr);
        exc->size = 8;
        Inst* nz = f->emitEnd(b, Op::Ne, IT_W, IRFunc::zeroLoc, exc, f->emitConstEnd(b, 0, IT_W));
        nz->ptr = true;
        Block* ok = f->newBlock(nullptr);
        Inst* br = irEmitCondBr(f, b, nz, blkCatch, ok, IRFunc::zeroLoc);
        br->aux = 2;
        b = ok;
      };
      auto packArgsRaw = [&](Block* b, Inst* const* ca, size_t n) __attribute__((noinline)) -> Inst* {
        if (!n)
          return f->emitConstEnd(b, 0, IT_W);
        Inst* arrSlot = getCallArgsSlot((u32)(n * 8));
        for (size_t k = 0; k < n; k++) {
          Inst* p = k ? f->emitEnd(b, Op::Add, IT_W, IRFunc::zeroLoc, arrSlot, f->emitConstEnd(b, (i64)(k * 8), IT_W)) : arrSlot;
          Inst* v = ca[k];
          if (v->ty == IT_F32)
            v = f->emitEnd(b, Op::Bitcast, IT_W, IRFunc::zeroLoc, v);
          f->emitEnd(b, Op::Store, IT_VOID, IRFunc::zeroLoc, p, v)->size = 8;
        }
        return arrSlot;
      };
      auto packArgsToSlot = [&](Block* b, const std::vector<Inst*>& ca) -> Inst* {
        return packArgsRaw(b, ca.data(), ca.size());
      };
      auto unpackRet = [&](Block* b, Inst* rawRet, JType rty) -> Inst* {
        if (rty == JT_INT)
          return ext(b, Op::SExt, rawRet, 32);
        if (rty == JT_FLOAT)
          return f->emitEnd(b, Op::Bitcast, IT_F32, IRFunc::zeroLoc, rawRet);
        if (rty == JT_DOUBLE)
          return f->emitEnd(b, Op::Bitcast, IT_F64, IRFunc::zeroLoc, rawRet);
        return rawRet;
      };
      auto emitHostCallPtr = [&](Block*& b, const char* nm, u8 rty, Inst* const* args, size_t n) __attribute__((noinline)) -> Inst* {
        if (!blkCatch) {
          Inst* c = f->emitEnd(b, Op::Call, rty);
          c->imm = ensureHost(nm);
          for (size_t i = 0; i < n; i++)
            addArg(c, args[i]);
          return c;
        }
        ensureHost(nm);
        const HostMeta& hm = hostMeta[nm];
        Inst* buf = packArgsRaw(b, args, n);
        Inst* raw = emitRawHostCall(b, "jvm_try_host", IT_W,
                                    {f->emitConstEnd(b, (intptr_t)hm.fn, IT_W), buf,
                                     f->emitConstEnd(b, (i64)n, IT_W), f->emitConstEnd(b, (i64)hm.sigCode, IT_W)});
        emitCheckPendExc(b);
        if (rty == IT_VOID)
          return nullptr;
        if (rty == IT_F32)
          return f->emitEnd(b, Op::Bitcast, IT_F32, IRFunc::zeroLoc, raw);
        if (rty == IT_F64)
          return f->emitEnd(b, Op::Bitcast, IT_F64, IRFunc::zeroLoc, raw);
        return raw;
      };
      auto emitHostCallVec = [&](Block*& b, const char* nm, u8 rty, const std::vector<Inst*>& args) -> Inst* {
        return emitHostCallPtr(b, nm, rty, args.data(), args.size());
      };
      auto emitHostCall = [&](Block*& b, const char* nm, u8 rty, std::initializer_list<Inst*> args) -> Inst* {
        return emitHostCallPtr(b, nm, rty, args.begin(), args.size());
      };
      auto emitTrap = [&](int32_t kind, Inst* idx, Inst* lenV) -> Block* {
        Block* tb = f->newBlock(nullptr);
        if (blkCatch) {
          emitRawHostCall(tb, "jvm_set_oob", IT_VOID,
                          {f->emitConstEnd(tb, kind, IT_W),
                           idx ? idx : f->emitConstEnd(tb, 0, IT_W),
                           lenV ? lenV : f->emitConstEnd(tb, 0, IT_W),
                           f->emitConstEnd(tb, (intptr_t)&cls, IT_W),
                           f->emitConstEnd(tb, (intptr_t)&m, IT_W),
                           f->emitConstEnd(tb, (i64)curPc, IT_W)});
          irEmitBr(f, tb, blkCatch, IRFunc::zeroLoc);
          return tb;
        }
        emitRawHostCall(tb, "jvm_throw_oob", IT_VOID,
                        {f->emitConstEnd(tb, kind, IT_W),
                         idx ? idx : f->emitConstEnd(tb, 0, IT_W),
                         lenV ? lenV : f->emitConstEnd(tb, 0, IT_W)});
        f->emitEnd(tb, Op::Ret, IT_VOID)->imm = RET_NEVER;
        return tb;
      };
      auto emitNullCheck = [&](Inst* ref) {
        if (blkNonNull.count(ref))
          return;
        Inst* eq = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ref, f->emitConstEnd(cur, 0, IT_W));
        eq->ptr = true;
        Block* ok = f->newBlock(nullptr);
        Inst* br = irEmitCondBr(f, cur, eq, emitTrap(0, nullptr, nullptr), ok, IRFunc::zeroLoc);
        br->aux = 2;  // trap rarely taken
        cur = ok;
        blkNonNull.insert(ref);
      };
      auto emitClinitCheck = [&](JClass* tc) {
        if (!tc || tc == &cls || rt.isAssignableFrom(tc, &cls) || !rt.needsClinit(tc))
          return;
        Inst* addr = f->emitConstEnd(cur, (intptr_t)&tc->clinitDone, IT_W);
        Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, addr);
        ld->size = 1;
        ld->sign = false;
        Block* doInit = f->newBlock(nullptr);
        Block* ok = f->newBlock(nullptr);
        Inst* br = irEmitCondBr(f, cur, f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ld, f->emitConstEnd(cur, 0, IT_W)), doInit, ok, IRFunc::zeroLoc);
        br->aux = 2;
        emitHostCall(doInit, "jvm_clinit", IT_VOID, {f->emitConstEnd(doInit, (intptr_t)tc, IT_W)});
        irEmitBr(f, doInit, ok, IRFunc::zeroLoc);
        cur = ok;
      };
      auto emitElemAddr = [&](Inst* arr, Inst* idx, uint32_t shift, bool skipBounds = false, bool skipNull = false) -> Inst* {
        if (!skipBounds) {
          if (!skipNull)
            emitNullCheck(arr);
          Inst* lp = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W));
          Inst* alen = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, lp);
          alen->size = 4;
          alen->sign = false;
          alen->tc = kTcArrLen;
          Block* ok = f->newBlock(nullptr);
          Inst* br = irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, IRFunc::zeroLoc, idx, alen), ok, emitTrap(1, idx, alen), IRFunc::zeroLoc);
          br->aux = 999;  // in-bounds overwhelmingly likely
          cur = ok;
        }
        Inst* base = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)sizeof(JHeader), IT_W));
        Inst* disp = shift ? f->emitEnd(cur, Op::Shl, IT_W, IRFunc::zeroLoc, idx, f->emitConstEnd(cur, shift, IT_W)) : idx;
        return f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, base, disp);
      };
      auto emitFConst = [&](float fv) {
        uint32_t b = 0;
        memcpy(&b, &fv, 4);
        return f->emitConstEnd(cur, (i64)b, IT_F32);
      };
      auto emitDConst = [&](double dv) { return f->emitConstEnd(cur, (i64)vmF64Bits(dv), IT_F64); };
      auto emitInlineBumpAlloc = [&](Block*& curB, size_t bytes, auto&& initFast, auto&& emitSlow) -> Inst* {
        size_t aligned = std::max<size_t>(16, (bytes + 15u) & ~15u);
        uint32_t sc = (uint32_t)(aligned >> 4);
        Inst* ptrAddr = f->emitConstEnd(curB, (intptr_t)&gHeap.fastBump[sc].ptr, IT_W);
        Inst* endAddr = f->emitConstEnd(curB, (intptr_t)&gHeap.fastBump[sc].end, IT_W);
        Inst* p = f->emitEnd(curB, Op::Load, IT_W, IRFunc::zeroLoc, ptrAddr);
        p->size = 8;
        p->tc = kTcBump;
        Inst* next = f->emitEnd(curB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(curB, (i64)aligned, IT_W));
        Inst* endV = f->emitEnd(curB, Op::Load, IT_W, IRFunc::zeroLoc, endAddr);
        endV->size = 8;
        endV->tc = kTcBump;
        Inst* resSlot = mkValSlot(0);
        Block *fastB = f->newBlock(nullptr), *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
        vmEmitCondBrProb(f, curB, f->emitEnd(curB, Op::LeU, IT_W, IRFunc::zeroLoc, next, endV), fastB, slowB, VM_PROB_LIKELY);
        Inst* stBump = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, ptrAddr, next);
        stBump->size = 8;
        stBump->tc = kTcBump;
        initFast(fastB, p, aligned);
        storeTo(fastB, resSlot, p);
        irEmitBr(f, fastB, joinB, IRFunc::zeroLoc);
        Inst* slowRes = emitSlow(slowB);
        storeTo(slowB, resSlot, slowRes);
        irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
        curB = joinB;
        Inst* res = loadFrom(curB, resSlot, IT_W);
        blkNonNull.insert(res);
        return res;
      };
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
        else if (e.tag == CP_String) {
          Inst* s = f->emitConstEnd(cur, (intptr_t)jvmInternString(cls.utf8((uint16_t)e.u1)), IT_W);
          blkNonNull.insert(s);
          stk.push_back({s, JT_REF});
        } else if (e.tag == CP_Class) {
          Inst* c = f->emitConstEnd(cur, (intptr_t)jvmClassObj(rt.resolveClass(cls.utf8((uint16_t)e.u1))), IT_W);
          blkNonNull.insert(c);
          stk.push_back({c, JT_REF});
        }
      };
      auto emitRawVirtualCall = [&](Block*& b, const std::string& mn, const std::string& md,
                                    const std::vector<Inst*>& ca, JType rty, uint32_t vtableIdx = ~0u) -> Inst* {
        Inst* buf = packArgsToSlot(b, ca);
        Inst* raw = emitRawHostCall(b, blkCatch ? "jvm_try_invoke_virtual" : "jvm_invoke_virtual", IT_W,
                                    {ca[0], f->emitConstEnd(b, (intptr_t)pinStr(mn), IT_W),
                                     f->emitConstEnd(b, (intptr_t)pinStr(md), IT_W), buf,
                                     f->emitConstEnd(b, (i64)ca.size(), IT_W), f->emitConstEnd(b, (i64)vtableIdx, IT_W)});
        emitCheckPendExc(b);
        return rty != JT_VOID ? unpackRet(b, raw, rty) : nullptr;
      };

      size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len;
      bool term = false;
      while (pc < endPc && !term) {
        curPc = pc;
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
          Inst* lv = loadFrom(cur, locSlot[idx * 3 + (size_t)irKind(ty)], ty);
          if (t == JT_REF && idx < locAlwaysNonNull.size() && locAlwaysNonNull[idx])
            blkNonNull.insert(lv);
          stk.push_back({lv, t});
        } else if (op >= 0x36 && op <= 0x4e) {
          size_t idx = op <= 0x3a ? code[pc + 1] : (size_t)((op - 0x3b) & 3);
          SVal v = pop();
          storeTo(cur, locSlot[idx * 3 + (size_t)irKind(v.v->ty)], v.v);
        } else if (op >= 0x2e && op <= 0x35) {
          const ElemDesc& e = kArrElem[op - 0x2e];
          Inst *idx = pop().v, *arr = pop().v;
          Inst* addr = emitElemAddr(arr, idx, e.shift, bcePc[pc] != 0, nullFreePc[pc] != 0);
          u8 rty = toIRType(e.ty);
          Inst* ld = f->emitEnd(cur, Op::Load, rty, IRFunc::zeroLoc, addr);
          ld->size = (u8)(1u << e.shift);
          ld->sign = e.sign;
          ld->tc = (u8)(kTcArrBase + (op - 0x2e));
          stk.push_back({ld, e.ty});
        } else if (op >= 0x4f && op <= 0x56) {
          const ElemDesc& e = kArrElem[op - 0x4f];
          SVal val = pop();
          Inst *idx = pop().v, *arr = pop().v;
          Inst* addr = emitElemAddr(arr, idx, e.shift, bcePc[pc] != 0, nullFreePc[pc] != 0);
          Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, val.v);
          st->size = (u8)(1u << e.shift);
          st->tc = (u8)(kTcArrBase + (op - 0x4f));
        } else if (op >= 0x57 && op <= 0x5f) {
          applyStackOp(op, stk, [](const SVal& v) { return isCat2(v.ty); });
        } else if (op >= 0x60 && op <= 0x73) {
          static constexpr Op kIntOps[5] = {Op::Add, Op::Sub, Op::Mul, Op::DivS, Op::RemS};
          static constexpr Op kFltOps[4] = {Op::FAdd, Op::FSub, Op::FMul, Op::FDiv};
          int k = (op - 0x60) >> 2, sub = (op - 0x60) & 3;
          Inst *b = pop().v, *a = pop().v;
          if (sub >= 2) {
            if (k == 4) {
              Inst* r = emitHostCall(cur, sub == 2 ? "jvm_frem" : "jvm_drem", sub == 2 ? IT_F32 : IT_F64, {a, b});
              stk.push_back({r, sub == 2 ? JT_FLOAT : JT_DOUBLE});
            } else
              stk.push_back({f->emitEnd(cur, kFltOps[k], sub == 2 ? IT_F32 : IT_F64, IRFunc::zeroLoc, a, b), sub == 2 ? JT_FLOAT : JT_DOUBLE});
          } else {
            if (k >= 3) {
              Block* ok = f->newBlock(nullptr);
              Inst* br = irEmitCondBr(f, cur, f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, 0, IT_W)),
                                      emitTrap(2, nullptr, nullptr), ok, IRFunc::zeroLoc);
              br->aux = 2;
              cur = ok;
              if (sub == 1) {
                // Guard INT64_MIN / -1 and INT64_MIN % -1 against hardware SIGFPE.
                Inst* isMin = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, a, f->emitConstEnd(cur, INT64_MIN, IT_W));
                Inst* isM1 = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, -1, IT_W));
                Inst* ovf = f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc, isMin, isM1);
                Block *ovfB = f->newBlock(nullptr), *normB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                Inst* resSlot = mkValSlot(0);
                Inst* br2 = irEmitCondBr(f, cur, ovf, ovfB, normB, IRFunc::zeroLoc);
                br2->aux = 2;
                storeTo(ovfB, resSlot, f->emitConstEnd(ovfB, k == 3 ? INT64_MIN : 0, IT_W));
                irEmitBr(f, ovfB, joinB, IRFunc::zeroLoc);
                storeTo(normB, resSlot, f->emitEnd(normB, kIntOps[k], IT_W, IRFunc::zeroLoc, a, b));
                irEmitBr(f, normB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                stk.push_back({loadFrom(cur, resSlot, IT_W), JT_LONG});
                pc = nxt;
                continue;
              }
            }
            Inst* r = f->emitEnd(cur, kIntOps[k], IT_W, IRFunc::zeroLoc, a, b);
            stk.push_back({(sub == 0 && !noSextPc[pc]) ? ext(cur, Op::SExt, r, 32) : r, sub == 0 ? JT_INT : JT_LONG});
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
          Inst* sum = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, (int8_t)code[pc + 2], IT_W));
          storeTo(cur, locSlot[idx * 3], noSextPc[pc] ? sum : ext(cur, Op::SExt, sum, 32));
        } else if (op == 0xc4) {
          uint8_t sub = code[pc + 1];
          uint16_t idx = rdU2(code, pc + 2);
          if (sub == 0x84) {
            Inst* v = loadFrom(cur, locSlot[(size_t)idx * 3], IT_W);
            Inst* sum = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, rdS2(code, pc + 4), IT_W));
            storeTo(cur, locSlot[(size_t)idx * 3], noSextPc[pc] ? sum : ext(cur, Op::SExt, sum, 32));
          } else if (sub >= 0x15 && sub <= 0x19) {
            JType t = (JType)(JT_INT + (sub - 0x15));
            u8 ty = toIRType(t);
            stk.push_back({loadFrom(cur, locSlot[(size_t)idx * 3 + (size_t)irKind(ty)], ty), t});
          } else if (sub >= 0x36 && sub <= 0x3a) {
            SVal v = pop();
            storeTo(cur, locSlot[(size_t)idx * 3 + (size_t)irKind(v.v->ty)], v.v);
          } else
            return false;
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
          // Fuse lcmp/fcmpl/fcmpg/dcmpl/dcmpg + if{eq,ne,lt,le,gt,ge} in the same basic block.
          if (nxt < endPc && code[nxt] >= 0x99 && code[nxt] <= 0x9e) {
            uint8_t brOp = code[nxt];
            int k = brOp - 0x99;  // 0:eq, 1:ne, 2:lt, 3:ge, 4:gt, 5:le
            Block* tb = tgtMap[(size_t)pcToBlk[(size_t)((intptr_t)nxt + rdS2(code, nxt + 1))]];
            Block* fb = tgtMap[(size_t)pcToBlk[nxt + 3]];
            Inst* cond = nullptr;
            bool swapTgt = false;
            if (op == 0x94) {
              cond = k == 0   ? f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, a, b)
                     : k == 1 ? f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, a, b)
                     : k == 2 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, a, b)
                     : k == 3 ? f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, b, a)
                     : k == 4 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, b, a)
                              : f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, a, b);
            } else {
              bool isG = (op == 0x96 || op == 0x98);
              if (k == 0)
                cond = f->emitEnd(cur, Op::FEq, IT_W, IRFunc::zeroLoc, a, b);
              else if (k == 1)
                cond = f->emitEnd(cur, Op::FNe, IT_W, IRFunc::zeroLoc, a, b);
              else if (!isG) {
                // cmpl (NaN -> -1)
                if (k == 4)
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, b, a);
                else if (k == 3)
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, b, a);
                else if (k == 2) {
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, b, a);
                  swapTgt = true;
                } else {
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, b, a);
                  swapTgt = true;
                }
              } else {
                // cmpg (NaN -> +1)
                if (k == 2)
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, a, b);
                else if (k == 5)
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, a, b);
                else if (k == 4) {
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, a, b);
                  swapTgt = true;
                } else {
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, a, b);
                  swapTgt = true;
                }
              }
            }
            spill(cur);
            if (tb == fb)
              irEmitBr(f, cur, tb, IRFunc::zeroLoc);
            else
              irEmitCondBr(f, cur, cond, swapTgt ? fb : tb, swapTgt ? tb : fb, IRFunc::zeroLoc);
            term = true;
            pc = nxt + 3;
            continue;
          }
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
          if (op == 0xa5 || op == 0xa6 || op == 0xc6 || op == 0xc7)
            cond->ptr = true;
          spill(cur);
          Block *tb = tgtMap[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS2(code, pc + 1))]], *fb = tgtMap[(size_t)pcToBlk[nxt]];
          if (tb == fb)
            irEmitBr(f, cur, tb, IRFunc::zeroLoc);
          else
            irEmitCondBr(f, cur, cond, tb, fb, IRFunc::zeroLoc);
          term = true;
        } else if (op == 0xa7 || op == 0xc8) {
          spill(cur);
          irEmitBr(f, cur, tgtMap[(size_t)pcToBlk[(size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1)))]], IRFunc::zeroLoc);
          term = true;
        } else if (op == 0xaa || op == 0xab) {
          Inst* key = pop().v;
          spill(cur);
          size_t p = (pc + 4) & ~(size_t)3;
          Block* defBlk = tgtMap[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p))]];
          std::vector<std::pair<int32_t, Block*>> cases;
          if (op == 0xaa) {
            int32_t lo = rdS4(code, p + 4), hi = rdS4(code, p + 8);
            for (int32_t i = 0; i <= hi - lo; i++)
              cases.push_back({lo + i, tgtMap[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4))]]});
          } else {
            for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
              cases.push_back({rdS4(code, p + 8 + (size_t)i * 8), tgtMap[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8))]]});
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
          Inst* rv = op == 0xb1 ? nullptr : pop().v;
          if (m.isSynchronized)
            emitRawHostCall(cur, "jvm_sync_exit", IT_VOID, {loadFrom(cur, syncSlot, IT_W)});
          if (rv)
            f->emitEnd(cur, Op::Ret, IT_VOID, IRFunc::zeroLoc, rv);
          else
            f->emitEnd(cur, Op::Ret, IT_VOID);
          term = true;
        } else if (op == 0xbf) {
          Inst* excVal = pop().v;
          if (blkCatch) {
            emitRawHostCall(cur, "jvm_set_throw_obj", IT_VOID,
                            {excVal, f->emitConstEnd(cur, (intptr_t)&cls, IT_W),
                             f->emitConstEnd(cur, (intptr_t)&m, IT_W), f->emitConstEnd(cur, (i64)pc, IT_W)});
            irEmitBr(f, cur, blkCatch, IRFunc::zeroLoc);
          } else {
            emitRawHostCall(cur, "jvm_throw_obj", IT_VOID, {excVal});
            f->emitEnd(cur, Op::Ret, IT_VOID)->imm = RET_NEVER;
          }
          term = true;
        } else if (op == 0xb2 || op == 0xb3) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          if (op == 0xb2 && cn == "java/lang/System" && fn == "out")
            stk.push_back({f->emitConstEnd(cur, (intptr_t)gSystemOut, IT_W), JT_REF});
          else if (op == 0xb2 && cn == "java/lang/System" && fn == "err")
            stk.push_back({f->emitConstEnd(cur, (intptr_t)gSystemErr, IT_W), JT_REF});
          else if (op == 0xb2 && cn == "java/lang/System" && fn == "in")
            stk.push_back({f->emitConstEnd(cur, (intptr_t)gSystemIn, IT_W), JT_REF});
          else {
            JClass* tc = rt.resolveClass(cn);
            JClass* owner = nullptr;
            JField* jf = rt.findField(tc, fn, &owner);
            if (!owner || !jf)
              return false;
            emitClinitCheck(owner);
            Inst* addr = f->emitConstEnd(cur, (intptr_t)&owner->statics[jf->offset], IT_W);
            u8 ty = toIRType(jf->ty), sz = ty == IT_F32 ? 4 : 8;
            u8 stc = fieldTbaa(owner, jf->offset, true);
            if (op == 0xb2) {
              Inst* ld = f->emitEnd(cur, Op::Load, ty, IRFunc::zeroLoc, addr);
              ld->size = sz;
              ld->tc = stc;
              stk.push_back({jf->ty == JT_INT ? ext(cur, Op::SExt, ld, 32) : ld, jf->ty});
            } else {
              Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, pop().v);
              st->size = sz;
              st->tc = stc;
            }
          }
        } else if (op == 0xb4 || op == 0xb5) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          JClass* tc = rt.resolveClass(cn);
          JClass* owner = nullptr;
          JField* jf = rt.findField(tc, fn, &owner);
          if (!tc || !jf || !owner)
            return false;
          u8 ty = toIRType(jf->ty);
          u8 tcCls = fieldTbaa(owner, jf->offset, false);
          Inst *val = op == 0xb5 ? pop().v : nullptr, *objPtr = pop().v;
          emitNullCheck(objPtr);
          Inst* addr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(cur, jf->offset, IT_W));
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
        } else if (op >= 0xb6 && op <= 0xb9) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          std::vector<char> pRaw;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty, &pRaw);
          std::vector<Inst*> ca(pty.size() + (op != 0xb8 ? 1 : 0));
          for (size_t k = ca.size(); k--;)
            ca[k] = pop().v;

          auto pushRes = [&](Inst* r) {
            if (rty != JT_VOID)
              stk.push_back({rty == JT_INT ? ext(cur, Op::SExt, r, 32) : r, rty});
          };
          auto lowerBuiltin = [&]() -> bool {
            auto emitUnboxLoad = [&](JClass* boxCls, u8 irTy, u8 sz, bool sgn, JType jty) -> bool {
              emitNullCheck(ca[0]);
              Inst* ld = f->emitEnd(cur, Op::Load, irTy, IRFunc::zeroLoc,
                                    f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, boxCls->fields[0].offset, IT_W)));
              ld->size = sz;
              ld->sign = sgn;
              ld->tc = kTcBoxVal;
              stk.push_back({ld, jty});
              return true;
            };
            if (cn == "java/lang/Object" && mn == "<init>")
              return true;
            if (!cn.empty() && cn[0] == '[' && mn == "clone")
              return pushRes(emitHostCall(cur, "jvm_arr_clone", IT_W, {ca[0]})), true;
            if (cn == "java/io/PrintStream" && (mn == "printf" || mn == "format") && pRaw.size() == 3)
              return pushRes(emitHostCall(cur, "jvm_printf", IT_W, {ca[0], ca[2], ca[3]})), true;
            if (cn == "java/lang/Math" || cn == "java/lang/StrictMath") {
              if (mn == "sqrt")
                return stk.push_back({f->emitEnd(cur, Op::FSqrt, IT_F64, IRFunc::zeroLoc, ca[0]), JT_DOUBLE}), true;
              if (mn == "abs") {
                if (pRaw[0] == 'I')
                  return stk.push_back({ext(cur, Op::SExt, f->emitEnd(cur, Op::Abs, IT_W, IRFunc::zeroLoc, ca[0]), 32), JT_INT}), true;
                if (pRaw[0] == 'J')
                  return stk.push_back({f->emitEnd(cur, Op::Abs, IT_W, IRFunc::zeroLoc, ca[0]), JT_LONG}), true;
                return stk.push_back({f->emitEnd(cur, Op::FAbs, pRaw[0] == 'F' ? IT_F32 : IT_F64, IRFunc::zeroLoc, ca[0]), pRaw[0] == 'F' ? JT_FLOAT : JT_DOUBLE}), true;
              }
              if (mn == "min" || mn == "max") {
                bool isMin = (mn == "min");
                if (pRaw[0] == 'I' || pRaw[0] == 'J')
                  return stk.push_back({f->emitEnd(cur, isMin ? Op::SMin : Op::SMax, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), pRaw[0] == 'I' ? JT_INT : JT_LONG}), true;
                Inst* r = f->emitEnd(cur, isMin ? Op::FMin : Op::FMax, pRaw[0] == 'F' ? IT_F32 : IT_F64, IRFunc::zeroLoc, ca[0], ca[1]);
                r->imm = FMM_IEEE;
                return stk.push_back({r, pRaw[0] == 'F' ? JT_FLOAT : JT_DOUBLE}), true;
              }
              if (mn == "floor" || mn == "ceil") {
                Inst* r = f->emitEnd(cur, Op::FRound, IT_F64, IRFunc::zeroLoc, ca[0]);
                r->imm = mn == "floor" ? FR_FLOOR : FR_CEIL;
                return stk.push_back({r, JT_DOUBLE}), true;
              }
            } else if (cn == "java/lang/String") {
              if (mn == "length" || mn == "isEmpty") {
                emitNullCheck(ca[0]);
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
                ld->size = 4;
                ld->sign = true;
                ld->tc = TC_RO;
                if (mn == "length")
                  return stk.push_back({ld, JT_INT}), true;
                return pushRes(f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ld, f->emitConstEnd(cur, 0, IT_W))), true;
              }
              if (mn == "toString")
                return stk.push_back({ca[0], JT_REF}), true;
            } else if ((cn == "java/util/ArrayList" || cn == "java/util/List") && !blkCatch) {
              bool isExactAl = (cn == "java/util/ArrayList");
              auto emitAlGuard = [&](Block* slowB) {
                emitNullCheck(ca[0]);
                if (!isExactAl) {
                  Inst* cp = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, (i64)offsetof(JHeader, cls), IT_W));
                  Inst* dc = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, cp);
                  dc->size = 8;
                  dc->tc = kTcCls;
                  Inst* ok = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(cur, (intptr_t)rt.clsArrayList, IT_W));
                  ok->ptr = true;
                  Block* fastB = f->newBlock(nullptr);
                  vmEmitCondBrProb(f, cur, ok, fastB, slowB, VM_PROB_LIKELY);
                  cur = fastB;
                }
              };
              const i64 kAlDataOff = (i64)(sizeof(JHeader) + offsetof(JArrayListFields, data));
              const i64 kAlSizeOff = (i64)(sizeof(JHeader) + offsetof(JArrayListFields, size));
              if (mn == "size") {
                if (isExactAl) {
                  emitNullCheck(ca[0]);
                  Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                        f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlSizeOff, IT_W)));
                  ld->size = 4;
                  ld->sign = true;
                  ld->tc = kTcAlSize;
                  return stk.push_back({ld, JT_INT}), true;
                }
                Inst* resSlot = mkValSlot(0);
                Block *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                emitAlGuard(slowB);
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlSizeOff, IT_W)));
                ld->size = 4;
                ld->sign = true;
                ld->tc = kTcAlSize;
                storeTo(cur, resSlot, ld);
                irEmitBr(f, cur, joinB, IRFunc::zeroLoc);
                storeTo(slowB, resSlot, ext(slowB, Op::SExt, emitHostCall(slowB, "jvm_list_size", IT_W, {ca[0]}), 32));
                irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                return stk.push_back({loadFrom(cur, resSlot, IT_W), JT_INT}), true;
              }
              if (mn == "isEmpty" && isExactAl) {
                emitNullCheck(ca[0]);
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlSizeOff, IT_W)));
                ld->size = 4;
                ld->sign = true;
                ld->tc = kTcAlSize;
                return pushRes(f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ld, f->emitConstEnd(cur, 0, IT_W))), true;
              }
              if (mn == "get" || mn == "set") {
                bool isSet = (mn == "set");
                Inst* resSlot = mkValSlot(0);
                Block *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                emitAlGuard(slowB);
                Inst* sz = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlSizeOff, IT_W)));
                sz->size = 4;
                sz->sign = false;
                sz->tc = kTcAlSize;
                Block* inB = f->newBlock(nullptr);
                vmEmitCondBrProb(f, cur, f->emitEnd(cur, Op::LtU, IT_W, IRFunc::zeroLoc, ca[1], sz), inB, slowB, VM_PROB_LIKELY);
                cur = inB;
                Inst* data = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                        f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlDataOff, IT_W)));
                data->size = 8;
                data->tc = kTcAlData;
                Inst* ep = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, data, f->emitConstEnd(cur, (i64)sizeof(JHeader), IT_W)),
                                      f->emitEnd(cur, Op::Shl, IT_W, IRFunc::zeroLoc, ca[1], f->emitConstEnd(cur, 3, IT_W)));
                Inst* ev = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, ep);
                ev->size = 8;
                ev->tc = (u8)(kTcArrBase + 4);
                if (isSet) {
                  Inst* stV = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, ep, ca[2]);
                  stV->size = 8;
                  stV->tc = (u8)(kTcArrBase + 4);
                }
                storeTo(cur, resSlot, ev);
                irEmitBr(f, cur, joinB, IRFunc::zeroLoc);
                Inst* slowRes = isSet ? emitHostCall(slowB, isExactAl ? "jvm_al_set" : "jvm_list_set", IT_W, {ca[0], ca[1], ca[2]})
                                      : emitHostCall(slowB, isExactAl ? "jvm_al_get" : "jvm_list_get", IT_W, {ca[0], ca[1]});
                storeTo(slowB, resSlot, slowRes);
                irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                return stk.push_back({loadFrom(cur, resSlot, IT_W), JT_REF}), true;
              }
              if (mn == "add" && pRaw.size() == 1) {
                Inst* resSlot = mkValSlot(0);
                Block *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                emitAlGuard(slowB);
                Inst* data = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                        f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlDataOff, IT_W)));
                data->size = 8;
                data->tc = kTcAlData;
                Inst* hasD = f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, data, f->emitConstEnd(cur, 0, IT_W));
                hasD->ptr = true;
                Block* chkCapB = f->newBlock(nullptr);
                vmEmitCondBrProb(f, cur, hasD, chkCapB, slowB, VM_PROB_LIKELY);
                cur = chkCapB;
                Inst* szAddr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, kAlSizeOff, IT_W));
                Inst* sz = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, szAddr);
                sz->size = 4;
                sz->sign = true;
                sz->tc = kTcAlSize;
                Inst* cap = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                       f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, data, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
                cap->size = 4;
                cap->sign = true;
                cap->tc = kTcArrLen;
                Block* storeB = f->newBlock(nullptr);
                vmEmitCondBrProb(f, cur, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, sz, cap), storeB, slowB, VM_PROB_LIKELY);
                cur = storeB;
                Inst* ep = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, data, f->emitConstEnd(cur, (i64)sizeof(JHeader), IT_W)),
                                      f->emitEnd(cur, Op::Shl, IT_W, IRFunc::zeroLoc, sz, f->emitConstEnd(cur, 3, IT_W)));
                Inst* stE = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, ep, ca[1]);
                stE->size = 8;
                stE->tc = (u8)(kTcArrBase + 4);
                Inst* stSz = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, szAddr,
                                        f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, sz, f->emitConstEnd(cur, 1, IT_W)));
                stSz->size = 4;
                stSz->tc = kTcAlSize;
                storeTo(cur, resSlot, f->emitConstEnd(cur, 1, IT_W));
                irEmitBr(f, cur, joinB, IRFunc::zeroLoc);
                storeTo(slowB, resSlot, ext(slowB, Op::SExt, emitHostCall(slowB, isExactAl ? "jvm_al_add" : "jvm_list_add", IT_W, {ca[0], ca[1]}), 32));
                irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                return stk.push_back({loadFrom(cur, resSlot, IT_W), JT_INT}), true;
              }
            } else if ((cn == "java/util/ArrayList$Itr" || cn == "java/util/Iterator") && !blkCatch) {
              const i64 kItrArrOff = (i64)(sizeof(JHeader) + offsetof(JItrFields, arr));
              const i64 kItrIdxOff = (i64)(sizeof(JHeader) + offsetof(JItrFields, idx));
              const i64 kItrLenOff = (i64)(sizeof(JHeader) + offsetof(JItrFields, len));
              if (mn == "hasNext") {
                emitNullCheck(ca[0]);
                Inst* resSlot = mkValSlot(0);
                Block *fastB = f->newBlock(nullptr), *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                Inst* dc = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, (i64)offsetof(JHeader, cls), IT_W)));
                dc->size = 8;
                dc->tc = kTcCls;
                Inst* ok = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(cur, (intptr_t)rt.clsItr, IT_W));
                ok->ptr = true;
                vmEmitCondBrProb(f, cur, ok, fastB, slowB, VM_PROB_LIKELY);
                Inst* idx = f->emitEnd(fastB, Op::Load, IT_W, IRFunc::zeroLoc,
                                       f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(fastB, kItrIdxOff, IT_W)));
                idx->size = 4;
                idx->sign = true;
                idx->tc = kTcItrIdx;
                Inst* lenV = f->emitEnd(fastB, Op::Load, IT_W, IRFunc::zeroLoc,
                                        f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(fastB, kItrLenOff, IT_W)));
                lenV->size = 4;
                lenV->sign = true;
                lenV->tc = kTcAlSize;
                storeTo(fastB, resSlot, f->emitEnd(fastB, Op::LtS, IT_W, IRFunc::zeroLoc, idx, lenV));
                irEmitBr(f, fastB, joinB, IRFunc::zeroLoc);
                storeTo(slowB, resSlot, ext(slowB, Op::SExt, emitHostCall(slowB, "jvm_itr_has", IT_W, {ca[0]}), 32));
                irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                return stk.push_back({loadFrom(cur, resSlot, IT_W), JT_INT}), true;
              }
              if (mn == "next") {
                emitNullCheck(ca[0]);
                Inst* resSlot = mkValSlot(0);
                Block *chkClsB = f->newBlock(nullptr), *chkLenB = f->newBlock(nullptr), *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                Inst* dc = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, (i64)offsetof(JHeader, cls), IT_W)));
                dc->size = 8;
                dc->tc = kTcCls;
                Inst* ok = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(cur, (intptr_t)rt.clsItr, IT_W));
                ok->ptr = true;
                vmEmitCondBrProb(f, cur, ok, chkClsB, slowB, VM_PROB_LIKELY);
                Inst* idxAddr = f->emitEnd(chkClsB, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(chkClsB, kItrIdxOff, IT_W));
                Inst* idx = f->emitEnd(chkClsB, Op::Load, IT_W, IRFunc::zeroLoc, idxAddr);
                idx->size = 4;
                idx->sign = true;
                idx->tc = kTcItrIdx;
                Inst* lenV = f->emitEnd(chkClsB, Op::Load, IT_W, IRFunc::zeroLoc,
                                        f->emitEnd(chkClsB, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(chkClsB, kItrLenOff, IT_W)));
                lenV->size = 4;
                lenV->sign = true;
                lenV->tc = kTcAlSize;
                Inst* arr = f->emitEnd(chkClsB, Op::Load, IT_W, IRFunc::zeroLoc,
                                       f->emitEnd(chkClsB, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(chkClsB, kItrArrOff, IT_W)));
                arr->size = 8;
                arr->tc = kTcAlData;
                Inst* ok2 = f->emitEnd(chkClsB, Op::And, IT_W, IRFunc::zeroLoc,
                                       f->emitEnd(chkClsB, Op::LtS, IT_W, IRFunc::zeroLoc, idx, lenV),
                                       f->emitEnd(chkClsB, Op::Ne, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(chkClsB, 0, IT_W)));
                vmEmitCondBrProb(f, chkClsB, ok2, chkLenB, slowB, VM_PROB_LIKELY);
                Inst* ep = f->emitEnd(chkLenB, Op::Add, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(chkLenB, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(chkLenB, (i64)sizeof(JHeader), IT_W)),
                                      f->emitEnd(chkLenB, Op::Shl, IT_W, IRFunc::zeroLoc, idx, f->emitConstEnd(chkLenB, 3, IT_W)));
                Inst* ev = f->emitEnd(chkLenB, Op::Load, IT_W, IRFunc::zeroLoc, ep);
                ev->size = 8;
                ev->tc = (u8)(kTcArrBase + 4);
                Inst* stIdx = f->emitEnd(chkLenB, Op::Store, IT_VOID, IRFunc::zeroLoc, idxAddr,
                                         f->emitEnd(chkLenB, Op::Add, IT_W, IRFunc::zeroLoc, idx, f->emitConstEnd(chkLenB, 1, IT_W)));
                stIdx->size = 4;
                stIdx->tc = kTcItrIdx;
                storeTo(chkLenB, resSlot, ev);
                irEmitBr(f, chkLenB, joinB, IRFunc::zeroLoc);
                storeTo(slowB, resSlot, emitHostCall(slowB, "jvm_itr_next", IT_W, {ca[0]}));
                irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                return stk.push_back({loadFrom(cur, resSlot, IT_W), JT_REF}), true;
              }
            } else if (cn == "java/util/Random" && mn == "nextInt" && !blkCatch && rt.clsRandom && !rt.clsRandom->fields.empty()) {
              emitNullCheck(ca[0]);
              const u8 kSeedTc = fieldTbaa(rt.clsRandom, rt.clsRandom->fields[0].offset, false);
              Inst* seedAddr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, rt.clsRandom->fields[0].offset, IT_W));
              if (pRaw.empty()) {
                Inst* s = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, seedAddr);
                s->size = 8;
                s->tc = kSeedTc;
                Inst* ns = f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc,
                                                 f->emitEnd(cur, Op::Mul, IT_W, IRFunc::zeroLoc, s, f->emitConstEnd(cur, 0x5DEECE66DLL, IT_W)),
                                                 f->emitConstEnd(cur, 0xBLL, IT_W)),
                                      f->emitConstEnd(cur, (1LL << 48) - 1, IT_W));
                Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, seedAddr, ns);
                st->size = 8;
                st->tc = kSeedTc;
                Inst* r = ext(cur, Op::SExt, f->emitEnd(cur, Op::ShrL, IT_W, IRFunc::zeroLoc, ns, f->emitConstEnd(cur, 16, IT_W)), 32);
                return stk.push_back({r, JT_INT}), true;
              }
              Inst* bound = ca[1];
              Inst* resSlot = mkValSlot(0);
              Block *fastB = f->newBlock(nullptr), *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
              Inst* bPos = f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(cur, 0, IT_W), bound);
              Inst* bm1 = f->emitEnd(cur, Op::Sub, IT_W, IRFunc::zeroLoc, bound, f->emitConstEnd(cur, 1, IT_W));
              Inst* notPow2 = f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc, bound, bm1), f->emitConstEnd(cur, 0, IT_W));
              vmEmitCondBrProb(f, cur, f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc, bPos, notPow2), fastB, slowB, 990);
              Inst* s = f->emitEnd(fastB, Op::Load, IT_W, IRFunc::zeroLoc, seedAddr);
              s->size = 8;
              s->tc = kSeedTc;
              Inst* ns = f->emitEnd(fastB, Op::And, IT_W, IRFunc::zeroLoc,
                                    f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc,
                                               f->emitEnd(fastB, Op::Mul, IT_W, IRFunc::zeroLoc, s, f->emitConstEnd(fastB, 0x5DEECE66DLL, IT_W)),
                                               f->emitConstEnd(fastB, 0xBLL, IT_W)),
                                    f->emitConstEnd(fastB, (1LL << 48) - 1, IT_W));
              Inst* bits = f->emitEnd(fastB, Op::ShrL, IT_W, IRFunc::zeroLoc, ns, f->emitConstEnd(fastB, 17, IT_W));
              Inst* val = f->emitEnd(fastB, Op::RemS, IT_W, IRFunc::zeroLoc, bits, bound);
              Inst* chk = ext(fastB, Op::SExt,
                              f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc,
                                         f->emitEnd(fastB, Op::Sub, IT_W, IRFunc::zeroLoc, bits, val), bm1),
                              32);
              Block* okB = f->newBlock(nullptr);
              vmEmitCondBrProb(f, fastB, f->emitEnd(fastB, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(fastB, 0, IT_W), chk), okB, slowB, VM_PROB_LIKELY);
              Inst* st = f->emitEnd(okB, Op::Store, IT_VOID, IRFunc::zeroLoc, seedAddr, ns);
              st->size = 8;
              st->tc = kSeedTc;
              storeTo(okB, resSlot, ext(okB, Op::SExt, val, 32));
              irEmitBr(f, okB, joinB, IRFunc::zeroLoc);
              storeTo(slowB, resSlot, ext(slowB, Op::SExt, emitHostCall(slowB, "jvm_rng_intb", IT_W, {ca[0], bound}), 32));
              irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);
              cur = joinB;
              return stk.push_back({loadFrom(cur, resSlot, IT_W), JT_INT}), true;
            } else if (cn == "java/lang/Integer") {
              if (mn == "valueOf") {
                Inst* iv = pRaw[0] == 'I' ? ca[0] : emitHostCall(cur, "jvm_parse_i", IT_W, {ca[0]});
                if (!blkCatch && rt.clsInteger && rt.clsInteger->instSize <= kMaxSmallBytes) {
                  Inst* resSlot = mkValSlot(0);
                  Block *cacheB = f->newBlock(nullptr), *allocB = f->newBlock(nullptr), *hitB = f->newBlock(nullptr), *missB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                  Inst* off = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, iv, f->emitConstEnd(cur, 128, IT_W));
                  irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, IRFunc::zeroLoc, off, f->emitConstEnd(cur, 256, IT_W)), cacheB, allocB, IRFunc::zeroLoc);
                  Inst* cSlotAddr = f->emitEnd(cacheB, Op::Add, IT_W, IRFunc::zeroLoc,
                                               f->emitConstEnd(cacheB, (intptr_t)&gIntCache[0], IT_W),
                                               f->emitEnd(cacheB, Op::Shl, IT_W, IRFunc::zeroLoc, off, f->emitConstEnd(cacheB, 3, IT_W)));
                  Inst* cached = f->emitEnd(cacheB, Op::Load, IT_W, IRFunc::zeroLoc, cSlotAddr);
                  cached->size = 8;
                  Inst* hit = f->emitEnd(cacheB, Op::Ne, IT_W, IRFunc::zeroLoc, cached, f->emitConstEnd(cacheB, 0, IT_W));
                  hit->ptr = true;
                  vmEmitCondBrProb(f, cacheB, hit, hitB, missB, VM_PROB_LIKELY);
                  storeTo(hitB, resSlot, cached);
                  irEmitBr(f, hitB, joinB, IRFunc::zeroLoc);
                  storeTo(missB, resSlot, emitHostCall(missB, "jvm_box_i", IT_W, {iv}));
                  irEmitBr(f, missB, joinB, IRFunc::zeroLoc);
                  Inst* boxed = emitInlineBumpAlloc(
                      allocB, rt.clsInteger->instSize,
                      [&](Block* fastB, Inst* p, size_t) {
                        uint32_t vOff = rt.clsInteger->fields[0].offset;
                        f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, 0, IT_W))->size = vOff == 4 ? 4 : 8;
                        Inst* clsSt = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc,
                                                 f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)offsetof(JHeader, cls), IT_W)),
                                                 f->emitConstEnd(fastB, (intptr_t)rt.clsInteger, IT_W));
                        clsSt->size = 8;
                        clsSt->tc = kTcCls;
                        Inst* valSt = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc,
                                                 f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)vOff, IT_W)),
                                                 iv);
                        valSt->size = 4;
                        valSt->tc = kTcBoxVal;
                      },
                      [&](Block*& slowB) { return emitHostCall(slowB, "jvm_box_i", IT_W, {iv}); });
                  storeTo(allocB, resSlot, boxed);
                  irEmitBr(f, allocB, joinB, IRFunc::zeroLoc);
                  cur = joinB;
                  Inst* res = loadFrom(cur, resSlot, IT_W);
                  blkNonNull.insert(res);
                  return stk.push_back({res, JT_REF}), true;
                }
                return pushRes(emitHostCall(cur, "jvm_box_i", IT_W, {iv})), true;
              }
              if (mn == "intValue")
                return emitUnboxLoad(rt.clsInteger, IT_W, 4, true, JT_INT);
              if (mn == "toString" && pRaw.empty())
                return pushRes(emitHostCall(cur, "jvm_str_vali", IT_W, {emitHostCall(cur, "jvm_unbox_i", IT_W, {ca[0]})})), true;
              if (mn == "compare") {
                Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[1], ca[0]), f->emitConstEnd(cur, 1, IT_W), f->emitConstEnd(cur, 0, IT_W));
                return stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), f->emitConstEnd(cur, -1, IT_W), s1), JT_INT}), true;
              }
            } else if (cn == "java/lang/Long") {
              if (mn == "valueOf" && pRaw[0] != 'J')
                return pushRes(emitHostCall(cur, "jvm_box_l", IT_W, {emitHostCall(cur, "jvm_parse_l", IT_W, {ca[0]})})), true;
              if (mn == "longValue")
                return emitUnboxLoad(rt.clsLong, IT_W, 8, true, JT_LONG);
              if (mn == "toString" && pRaw.empty())
                return pushRes(emitHostCall(cur, "jvm_str_vall", IT_W, {emitHostCall(cur, "jvm_unbox_l", IT_W, {ca[0]})})), true;
              if (mn == "compare") {
                Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[1], ca[0]), f->emitConstEnd(cur, 1, IT_W), f->emitConstEnd(cur, 0, IT_W));
                return stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), f->emitConstEnd(cur, -1, IT_W), s1), JT_INT}), true;
              }
            } else if (cn == "java/lang/Double") {
              if (mn == "valueOf" && pRaw[0] != 'D')
                return pushRes(emitHostCall(cur, "jvm_box_d", IT_W, {emitHostCall(cur, "jvm_parse_d", IT_F64, {ca[0]})})), true;
              if (mn == "doubleValue")
                return emitUnboxLoad(rt.clsDouble, IT_F64, 8, true, JT_DOUBLE);
              if (mn == "toString" && pRaw.empty())
                return pushRes(emitHostCall(cur, "jvm_str_vald", IT_W, {emitHostCall(cur, "jvm_unbox_d", IT_F64, {ca[0]})})), true;
              if (mn == "doubleToLongBits" || mn == "doubleToRawLongBits")
                return stk.push_back({f->emitEnd(cur, Op::Bitcast, IT_W, IRFunc::zeroLoc, ca[0]), JT_LONG}), true;
              if (mn == "longBitsToDouble")
                return stk.push_back({f->emitEnd(cur, Op::Bitcast, IT_F64, IRFunc::zeroLoc, ca[0]), JT_DOUBLE}), true;
            } else if (cn == "java/lang/Float" && mn == "floatValue") {
              return emitUnboxLoad(rt.clsFloat, IT_F32, 4, true, JT_FLOAT);
            } else if (cn == "java/lang/Boolean" && mn == "booleanValue") {
              return emitUnboxLoad(rt.clsBoolean, IT_W, 1, false, JT_INT);
            } else if (cn == "java/lang/Character" && mn == "charValue") {
              return emitUnboxLoad(rt.clsCharacter, IT_W, 2, false, JT_INT);
            } else if (cn == "java/lang/Byte" && mn == "byteValue") {
              return emitUnboxLoad(rt.clsByte, IT_W, 1, true, JT_INT);
            } else if (cn == "java/lang/Short" && mn == "shortValue") {
              return emitUnboxLoad(rt.clsShort, IT_W, 2, true, JT_INT);
            }
            // Merged Enum inline lowering (for java/lang/Enum and all Enum subclasses).
            if (JClass* etc = rt.resolveClass(cn); etc && rt.isAssignableFrom(rt.clsEnum, etc)) {
              if (mn == "name" || (mn == "toString" && etc->isBuiltin)) {
                emitNullCheck(ca[0]);
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, rt.clsEnum->fields[0].offset, IT_W)));
                ld->size = 8;
                ld->tc = TC_RO;
                return stk.push_back({ld, JT_REF}), true;
              }
              if (mn == "ordinal") {
                emitNullCheck(ca[0]);
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                      f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, rt.clsEnum->fields[1].offset, IT_W)));
                ld->size = 4;
                ld->sign = true;
                ld->tc = TC_RO;
                return stk.push_back({ld, JT_INT}), true;
              }
              if (mn == "compareTo")
                return pushRes(emitHostCall(cur, "jvm_enum_cmp", IT_W, {ca[0], ca[1]})), true;
              if (etc == rt.clsEnum && mn == "equals")
                return pushRes(f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ca[0], ca[1])), true;
            }
            // Builtin Throwable.<init> (captures JIT source site) & getMessage.
            if (JClass* tc = rt.resolveClass(cn); tc && tc->isBuiltin && rt.isAssignableFrom(rt.clsThrowable, tc)) {
              if (mn == "<init>") {
                Inst* msgA = f->emitConstEnd(cur, 0, IT_W);
                Inst* causeA = f->emitConstEnd(cur, 0, IT_W);
                if (pRaw.size() == 1 && pRaw[0] == 'L') {
                  if (md.find("Throwable") != std::string::npos)
                    causeA = ca[1];
                  else
                    msgA = ca[1];
                } else if (pRaw.size() >= 2) {
                  msgA = ca[1];
                  causeA = ca[2];
                }
                emitHostCall(cur, "jvm_throwable_init", IT_VOID,
                             {ca[0], msgA, causeA, f->emitConstEnd(cur, (intptr_t)&cls, IT_W),
                              f->emitConstEnd(cur, (intptr_t)&m, IT_W), f->emitConstEnd(cur, (i64)pc, IT_W)});
                return true;
              }
              if (mn == "getMessage") {
                Inst* addr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, rt.clsThrowable->fields[0].offset, IT_W));
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, addr);
                ld->size = 8;
                return stk.push_back({ld, JT_REF}), true;
              }
              if (mn == "addSuppressed")
                return emitHostCall(cur, "jvm_throwable_addsup", IT_VOID, {ca[0], ca[1]}), true;
              if (mn == "getSuppressed")
                return pushRes(emitHostCall(cur, "jvm_throwable_getsup", IT_W, {ca[0]})), true;
              if (mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_obj_tostring", IT_W, {ca[0]})), true;
              if (mn == "getClass")
                return pushRes(emitHostCall(cur, "jvm_obj_getclass", IT_W, {ca[0]})), true;
            }
            // Generic unified descriptor-table host call for all remaining built-in JDK methods.
            if (const BuiltinDesc* bd = findBuiltinDesc(cn, mn, md, pRaw)) {
              std::vector<Inst*> args = ca;
              if (bd->hasDefArg)
                args.push_back(f->emitConstEnd(cur, bd->defArg, IT_W));
              Inst* res = emitHostCallVec(cur, bd->host, sigCharToIR(bd->sig[0]), args);
              pushRes(res);
              return true;
            }
            return false;
          };

          if (!lowerBuiltin()) {
            JClass* tc = rt.resolveClass(cn);
            if (!tc)
              return false;
            if (op == 0xb8 || op == 0xb7) {
              // invokestatic or invokespecial
              if (op == 0xb8)
                emitClinitCheck(tc);
              else
                emitNullCheck(ca[0]);
              JMethod* tm = rt.findMethod(tc, mn, md);
              if ((!tm || tm->isAbstract) && op == 0xb7)
                tm = rt.findIfaceDefaultMethod(tc, mn, md);
              if (!tm && tc->isBuiltin) {
                Inst* buf = packArgsToSlot(cur, ca);
                Inst* raw = emitRawHostCall(cur, blkCatch ? "jvm_try_builtin_call" : "jvm_builtin_call", IT_W,
                                            {f->emitConstEnd(cur, (intptr_t)pinStr(cn), IT_W),
                                             f->emitConstEnd(cur, (intptr_t)pinStr(mn), IT_W),
                                             f->emitConstEnd(cur, (intptr_t)pinStr(md), IT_W),
                                             buf, f->emitConstEnd(cur, (i64)ca.size(), IT_W)});
                emitCheckPendExc(cur);
                if (rty != JT_VOID)
                  stk.push_back({unpackRet(cur, raw, rty), rty});
              } else if (!tm) {
                return false;
              } else if (tm->irFuncIdx != ~0u && !blkCatch) {
                Inst* c = f->emitEnd(cur, Op::Call, toIRType(rty));
                c->imm = tm->irFuncIdx;
                for (Inst* a : ca)
                  addArg(c, a);
                pushRes(c);
              } else {
                // Callee fell back to interpreter or call is inside a try block: invoke via bridge.
                Inst* buf = packArgsToSlot(cur, ca);
                Inst* raw = emitRawHostCall(cur, blkCatch ? "jvm_try_invoke_method" : "jvm_invoke_method", IT_W,
                                            {f->emitConstEnd(cur, (intptr_t)tm->owner, IT_W),
                                             f->emitConstEnd(cur, (intptr_t)tm, IT_W), buf, f->emitConstEnd(cur, (i64)ca.size(), IT_W)});
                emitCheckPendExc(cur);
                if (rty != JT_VOID)
                  stk.push_back({unpackRet(cur, raw, rty), rty});
              }
            } else {
              // invokevirtual (0xb6) or invokeinterface (0xb9): Class Hierarchy Analysis (CHA)!
              emitNullCheck(ca[0]);
              uint32_t vidx = ~0u;
              if (op == 0xb6 && !tc->isInterface)
                if (JMethod* baseM = rt.findMethod(tc, mn, md))
                  vidx = baseM->vtableIdx;
              if (blkCatch) {
                Inst* r = emitRawVirtualCall(cur, mn, md, ca, rty, vidx);
                if (rty != JT_VOID)
                  stk.push_back({r, rty});
                pc = nxt;
                continue;
              }
              std::vector<JvmRuntime::ChaTarget> targets;
              rt.collectChaTargets(tc, mn, md, targets);

              auto emitTargetCall = [&](Block* b, const JvmRuntime::ChaTarget& t) -> Inst* {
                if (t.lambda) {
                  std::vector<Inst*> args;
                  for (size_t ci = 0; ci < t.lambda->capTypes.size(); ci++) {
                    JType ct = t.lambda->capTypes[ci];
                    u8 irTy = toIRType(ct);
                    Inst* capAddr = f->emitEnd(b, Op::Add, IT_W, IRFunc::zeroLoc, ca[0],
                                               f->emitConstEnd(b, (i64)(sizeof(JHeader) + sizeof(JLambdaBody) + ci * 8), IT_W));
                    Inst* capVal = f->emitEnd(b, Op::Load, irTy, IRFunc::zeroLoc, capAddr);
                    capVal->size = irTy == IT_F32 ? 4 : 8;
                    capVal->tc = TC_RO;
                    if (ct == JT_INT)
                      capVal = ext(b, Op::SExt, capVal, 32);
                    args.push_back(capVal);
                  }
                  for (size_t ai = 1; ai < ca.size(); ai++)
                    args.push_back(ca[ai]);
                  Inst* c = f->emitEnd(b, Op::Call, toIRType(rty));
                  c->imm = t.method->irFuncIdx;
                  for (Inst* a : args)
                    addArg(c, a);
                  return c;
                }
                Inst* c = f->emitEnd(b, Op::Call, toIRType(rty));
                c->imm = t.method->irFuncIdx;
                for (Inst* a : ca)
                  addArg(c, a);
                return c;
              };

              // Check whether all CHA targets are directly callable in RIR.
              JMethod* uniqueM = nullptr;
              JLambdaInfo* uniqueL = nullptr;
              bool allSame = !targets.empty();
              bool allJitted = !targets.empty();
              for (const auto& t : targets) {
                if (!t.method || t.method->irFuncIdx == ~0u || (t.lambda && !t.lambda->directJitOk)) {
                  allJitted = false;
                  allSame = false;
                  break;
                }
                if (!uniqueM) {
                  uniqueM = t.method;
                  uniqueL = t.lambda;
                } else if (t.method != uniqueM || t.lambda != uniqueL)
                  allSame = false;
              }

              if (allSame && allJitted && uniqueM) {
                // Monomorphic CHA devirtualization (regular method OR direct lambda!).
                Inst* c = emitTargetCall(cur, targets[0]);
                pushRes(c);
              } else if (allJitted && targets.size() >= 2 && targets.size() <= 4) {
                // Polymorphic inline dispatch (PIC): guarded direct calls so RIR can inline subclasses & lambdas!
                Inst* clsPtrAddr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, (i64)offsetof(JHeader, cls), IT_W));
                Inst* dynCls = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, clsPtrAddr);
                dynCls->size = 8;
                dynCls->tc = kTcCls;
                Inst* resSlot = rty != JT_VOID ? mkValSlot(irKind(toIRType(rty))) : nullptr;
                Block* joinB = f->newBlock(nullptr);
                for (size_t ti = 0; ti < targets.size(); ti++) {
                  Block* hitB = f->newBlock(nullptr);
                  Block* missB = f->newBlock(nullptr);
                  Inst* eq = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, dynCls, f->emitConstEnd(cur, (intptr_t)targets[ti].cls, IT_W));
                  eq->ptr = true;
                  Inst* br = irEmitCondBr(f, cur, eq, hitB, missB, IRFunc::zeroLoc);
                  if (ti + 1 == targets.size())
                    br->aux = 999;
                  Inst* c = emitTargetCall(hitB, targets[ti]);
                  if (resSlot)
                    storeTo(hitB, resSlot, rty == JT_INT ? ext(hitB, Op::SExt, c, 32) : c);
                  irEmitBr(f, hitB, joinB, IRFunc::zeroLoc);
                  cur = missB;
                }
                Inst* fbRes = emitRawVirtualCall(cur, mn, md, ca, rty, vidx);
                if (resSlot)
                  storeTo(cur, resSlot, fbRes);
                irEmitBr(f, cur, joinB, IRFunc::zeroLoc);
                cur = joinB;
                if (resSlot)
                  stk.push_back({loadFrom(cur, resSlot, toIRType(rty)), rty});
              } else {
                Inst* r = emitRawVirtualCall(cur, mn, md, ca, rty, vidx);
                if (rty != JT_VOID)
                  stk.push_back({r, rty});
              }
            }
          }
        } else if (op == 0xba) {
          // invokedynamic (StringConcatFactory)
          uint16_t cpIdx = rdU2(code, pc + 1);
          const CpEntry& indy = cls.cp[cpIdx];
          std::string nm, md;
          cls.nameAndType((uint16_t)indy.u2, nm, md);
          std::vector<JType> pty;
          std::vector<char> pRaw;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty, &pRaw);
          std::vector<Inst*> ca(pty.size());
          for (size_t k = ca.size(); k--;)
            ca[k] = pop().v;
          if (indy.u1 >= cls.bootstrapMethods.size())
            return false;
          const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
          std::string bCls, bNm, bDesc;
          if (bm.methodHandleIdx < cls.cp.size() && cls.cp[bm.methodHandleIdx].tag == CP_MethodHandle)
            cls.memberRef((uint16_t)cls.cp[bm.methodHandleIdx].u2, bCls, bNm, bDesc);
          if (bCls == "java/lang/invoke/LambdaMetafactory") {
            JLambdaInfo* linfo = rt.getOrCreateLambdaInfo(cls, cpIdx);
            if (!linfo)
              return false;
            Inst* buf = packArgsToSlot(cur, ca);
            Inst* lam = emitHostCall(cur, "jvm_new_lambda", IT_W,
                                     {f->emitConstEnd(cur, (intptr_t)linfo, IT_W), buf, f->emitConstEnd(cur, (i64)ca.size(), IT_W)});
            blkNonNull.insert(lam);
            stk.push_back({lam, JT_REF});
            pc = nxt;
            continue;
          }
          if (bCls == "java/lang/runtime/ObjectMethods" && bNm == "bootstrap") {
            JRecordBsmInfo* rinfo = rt.getOrCreateRecordBsmInfo(cls, cpIdx);
            if (!rinfo)
              return false;
            Inst* ip = f->emitConstEnd(cur, (intptr_t)rinfo, IT_W);
            if (rinfo->opName == "equals")
              stk.push_back({ext(cur, Op::SExt, emitHostCall(cur, "jvm_record_equals", IT_W, {ip, ca[0], ca[1]}), 32), JT_INT});
            else if (rinfo->opName == "hashCode")
              stk.push_back({ext(cur, Op::SExt, emitHostCall(cur, "jvm_record_hashcode", IT_W, {ip, ca[0]}), 32), JT_INT});
            else
              stk.push_back({emitHostCall(cur, "jvm_record_tostring", IT_W, {ip, ca[0]}), JT_REF});
            pc = nxt;
            continue;
          }
          if (bCls == "java/lang/runtime/SwitchBootstraps" && (bNm == "typeSwitch" || bNm == "enumSwitch")) {
            JSwitchBsmInfo* sinfo = rt.getOrCreateSwitchBsmInfo(cls, cpIdx, bNm == "enumSwitch");
            if (!sinfo)
              return false;
            Inst* ip = f->emitConstEnd(cur, (intptr_t)sinfo, IT_W);
            stk.push_back({ext(cur, Op::SExt, emitHostCall(cur, "jvm_switch_dispatch", IT_W, {ip, ca[0], ca[1]}), 32), JT_INT});
            pc = nxt;
            continue;
          }
          if (bCls != "java/lang/invoke/StringConcatFactory")
            return false;

          Inst* sb = emitHostCall(cur, "jvm_sb_new", IT_W, {});
          parseConcatRecipe(
              cls, bm, bNm, ca.size(),
              [&](size_t ai) {
                char r = pRaw[ai];
                const char* hn = r == 'Z' ? "jvm_sb_appz" : r == 'C'                         ? "jvm_sb_appc"
                                                        : (r == 'I' || r == 'B' || r == 'S') ? "jvm_sb_appi"
                                                        : r == 'J'                           ? "jvm_sb_appl"
                                                        : r == 'F'                           ? "jvm_sb_appf"
                                                        : r == 'D'                           ? "jvm_sb_appd"
                                                                                             : "jvm_sb_appobj";
                emitHostCall(cur, hn, IT_W, {sb, ca[ai]});
              },
              [&](const std::string& lit) {
                const char* p = pinStr(lit);
                emitHostCall(cur, "jvm_sb_appbytes", IT_W, {sb, f->emitConstEnd(cur, (intptr_t)p, IT_W), f->emitConstEnd(cur, (i64)lit.size(), IT_W)});
              });
          stk.push_back({emitHostCall(cur, "jvm_sb_tostr", IT_W, {sb}), JT_REF});
        } else if (op == 0xbb) {
          JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
          if (!tc)
            return false;
          emitClinitCheck(tc);
          if (tc == rt.clsStringBuilder || tc->name == "java/lang/StringBuffer") {
            stk.push_back({emitHostCall(cur, "jvm_sb_new", IT_W, {}), JT_REF});
          } else if (tc == rt.clsString) {
            stk.push_back({emitHostCall(cur, "jvm_new_strbox", IT_W, {}), JT_REF});
          } else if (tc->instSize <= kMaxSmallBytes) {
            Inst* objR = emitInlineBumpAlloc(
                cur, tc->instSize,
                [&](Block* fastB, Inst* p, size_t) {
                  Inst* z = f->emitConstEnd(fastB, 0, IT_W);
                  f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, p, z)->size = 8;
                  Inst* clsOff = f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)offsetof(JHeader, cls), IT_W));
                  Inst* clsSt = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, clsOff, f->emitConstEnd(fastB, (intptr_t)tc, IT_W));
                  clsSt->size = 8;
                  clsSt->tc = kTcCls;
                  for (uint32_t off = (uint32_t)sizeof(JHeader); off < tc->instSize; off += 8) {
                    Inst* fo = f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)off, IT_W));
                    f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, fo, z)->size = 8;
                  }
                },
                [&](Block*& slowB) { return emitHostCall(slowB, "jvm_newobj", IT_W, {f->emitConstEnd(slowB, (intptr_t)tc, IT_W)}); });
            stk.push_back({objR, JT_REF});
          } else {
            Inst* objR = emitHostCall(cur, "jvm_newobj", IT_W, {f->emitConstEnd(cur, (intptr_t)tc, IT_W)});
            blkNonNull.insert(objR);
            stk.push_back({objR, JT_REF});
          }
        } else if (op == 0xbc || op == 0xbd) {
          Inst* lenV = pop().v;
          bool isPrim = (op == 0xbc);
          uint8_t atype = isPrim ? code[pc + 1] : (uint8_t)HK_REF_ARRAY;
          JClass* ac = nullptr;
          if (isPrim)
            ac = (atype < countof(rt.primArrCls) && rt.primArrCls[atype]) ? rt.primArrCls[atype] : rt.resolveArrayClass(atypeArrayName(atype));
          else {
            std::string elemName = cls.className(rdU2(code, pc + 1));
            std::string arrName = (!elemName.empty() && elemName[0] == '[') ? ("[" + elemName) : ("[L" + elemName + ";");
            ac = rt.resolveArrayClass(arrName);
          }
          size_t elemSz = isPrim ? atypeSize(atype) : sizeof(void*);
          if (!blkCatch && lenV->op == Op::Const && lenV->imm >= 0 && (size_t)lenV->imm <= (kMaxSmallBytes - sizeof(JHeader)) / elemSz) {
            size_t total = sizeof(JHeader) + (size_t)lenV->imm * elemSz;
            Inst* arrR = emitInlineBumpAlloc(
                cur, total,
                [&](Block* fastB, Inst* p, size_t aligned) {
                  f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)atype, IT_W))->size = 4;
                  Inst* lenSt = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc,
                                           f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)offsetof(JHeader, len), IT_W)),
                                           f->emitConstEnd(fastB, lenV->imm, IT_W));
                  lenSt->size = 4;
                  lenSt->tc = kTcArrLen;
                  Inst* clsSt = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc,
                                           f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)offsetof(JHeader, cls), IT_W)),
                                           f->emitConstEnd(fastB, (intptr_t)ac, IT_W));
                  clsSt->size = 8;
                  clsSt->tc = kTcCls;
                  Inst* z = f->emitConstEnd(fastB, 0, IT_W);
                  for (size_t off = sizeof(JHeader); off < aligned; off += 8) {
                    Inst* fo = f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)off, IT_W));
                    f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, fo, z)->size = 8;
                  }
                },
                [&](Block*& slowB) {
                  return isPrim ? emitHostCall(slowB, "jvm_newarray", IT_W, {f->emitConstEnd(slowB, atype, IT_W), lenV})
                                : emitHostCall(slowB, "jvm_newrefarray", IT_W, {f->emitConstEnd(slowB, (intptr_t)ac, IT_W), lenV});
                });
            stk.push_back({arrR, JT_REF});
          } else {
            Inst* c = isPrim ? emitHostCall(cur, "jvm_newarray", IT_W, {f->emitConstEnd(cur, atype, IT_W), lenV})
                             : emitHostCall(cur, "jvm_newrefarray", IT_W, {f->emitConstEnd(cur, (intptr_t)ac, IT_W), lenV});
            blkNonNull.insert(c);
            stk.push_back({c, JT_REF});
          }
        } else if (op == 0xc5) {
          std::string arrName = cls.className(rdU2(code, pc + 1));
          int32_t ndims = code[pc + 3];
          std::vector<Inst*> dims((size_t)ndims);
          for (int32_t k = ndims; k-- > 0;)
            dims[(size_t)k] = pop().v;
          JClass* ac = rt.resolveArrayClass(arrName);
          Inst* dSlot = getCallArgsSlot((u32)(ndims * 4));
          for (int32_t k = 0; k < ndims; k++) {
            Inst* p = k ? f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, dSlot, f->emitConstEnd(cur, (i64)(k * 4), IT_W)) : dSlot;
            f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, p, dims[(size_t)k])->size = 4;
          }
          Inst* c = emitHostCall(cur, "jvm_multinewarray", IT_W,
                                 {f->emitConstEnd(cur, (intptr_t)ac, IT_W), dSlot, f->emitConstEnd(cur, ndims, IT_W)});
          blkNonNull.insert(c);
          stk.push_back({c, JT_REF});
        } else if (op == 0xbe) {
          Inst* arr = pop().v;
          emitNullCheck(arr);
          Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
          ld->size = 4;
          ld->sign = true;
          ld->tc = kTcArrLen;
          stk.push_back({ld, JT_INT});
        } else if (op == 0xc0) {
          // checkcast: fast leaf-class check or host call
          JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
          Inst* objPtr = pop().v;
          if (tc && !tc->isInterface && !tc->isArray && !rt.hasConcreteSubclass(tc)) {
            Block *nonNullB = f->newBlock(nullptr), *okB = f->newBlock(nullptr);
            Inst* isNull = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(cur, 0, IT_W));
            isNull->ptr = true;
            irEmitCondBr(f, cur, isNull, okB, nonNullB, IRFunc::zeroLoc);
            Inst* cp = f->emitEnd(nonNullB, Op::Add, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(nonNullB, (i64)offsetof(JHeader, cls), IT_W));
            Inst* dc = f->emitEnd(nonNullB, Op::Load, IT_W, IRFunc::zeroLoc, cp);
            dc->size = 8;
            dc->tc = kTcCls;
            Inst* match = f->emitEnd(nonNullB, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(nonNullB, (intptr_t)tc, IT_W));
            match->ptr = true;
            Inst* br = irEmitCondBr(f, nonNullB, match, okB, emitTrap(3, nullptr, nullptr), IRFunc::zeroLoc);
            br->aux = 999;
            cur = okB;
            stk.push_back({objPtr, JT_REF});
          } else {
            Inst* c = emitHostCall(cur, "jvm_checkcast", IT_W, {objPtr, f->emitConstEnd(cur, (intptr_t)tc, IT_W)});
            stk.push_back({c, JT_REF});
          }
        } else if (op == 0xc1) {
          // instanceof: fast leaf-class check or host call
          JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
          Inst* objPtr = pop().v;
          if (tc && !tc->isInterface && !tc->isArray && !rt.hasConcreteSubclass(tc)) {
            Inst* resSlot = mkValSlot(0);
            Block *nonNullB = f->newBlock(nullptr), *nullB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
            Inst* isNull = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(cur, 0, IT_W));
            isNull->ptr = true;
            irEmitCondBr(f, cur, isNull, nullB, nonNullB, IRFunc::zeroLoc);
            storeTo(nullB, resSlot, f->emitConstEnd(nullB, 0, IT_W));
            irEmitBr(f, nullB, joinB, IRFunc::zeroLoc);
            Inst* cp = f->emitEnd(nonNullB, Op::Add, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(nonNullB, (i64)offsetof(JHeader, cls), IT_W));
            Inst* dc = f->emitEnd(nonNullB, Op::Load, IT_W, IRFunc::zeroLoc, cp);
            dc->size = 8;
            dc->tc = kTcCls;
            Inst* match = f->emitEnd(nonNullB, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(nonNullB, (intptr_t)tc, IT_W));
            match->ptr = true;
            storeTo(nonNullB, resSlot, match);
            irEmitBr(f, nonNullB, joinB, IRFunc::zeroLoc);
            cur = joinB;
            stk.push_back({loadFrom(cur, resSlot, IT_W), JT_INT});
          } else {
            Inst* c = emitHostCall(cur, "jvm_instanceof", IT_W, {objPtr, f->emitConstEnd(cur, (intptr_t)tc, IT_W)});
            stk.push_back({ext(cur, Op::SExt, c, 32), JT_INT});
          }
        } else if (op == 0xc2) {
          emitHostCall(cur, "jvm_monitorenter", IT_VOID, {pop().v});
        } else if (op == 0xc3) {
          emitHostCall(cur, "jvm_monitorexit", IT_VOID, {pop().v});
        } else
          return false;
        pc = nxt;
      }
      if (!term && endPc < len) {
        spill(cur);
        irEmitBr(f, cur, tgtMap[(size_t)pcToBlk[endPc]], IRFunc::zeroLoc);
      }
      return true;
    };

    auto emitSimdOuterLoop = [&](const SimdOuterLoop& S, Block* guardB, Block* slowHdr,
                                 const std::vector<Block*>& outerTgt,
                                 const std::vector<uint8_t>& curBcePc, const std::vector<uint8_t>& curNullPc,
                                 const std::vector<uint8_t>& curNoSextPc) -> bool {
      const BceLoop& O = allCountedLoops[S.outerIdx];
      const BceLoop& I = allCountedLoops[S.innerIdx];
      const u32 W = simdF64Lanes;
      Block* g = guardB;
      auto checkG = [&](Inst* cond) { checkGuard(g, slowHdr, cond); };
      auto mkDConst = [&](Block* b, double dv) -> Inst* { return f->emitConstEnd(b, (i64)vmF64Bits(dv), IT_F64); };

      // 1. Preheader guard checks (any failure falls cleanly to original scalar outer loop slowHdr).
      Inst* xInit = loadFrom(g, locSlot[(size_t)O.ivLoc * 3], IT_W);
      Inst* oBoundV = emitBoundVal(g, slowHdr, O.bound);
      Inst* oBoundIncl = O.isLe ? oBoundV : f->emitEnd(g, Op::Sub, IT_W, IRFunc::zeroLoc, oBoundV, f->emitConstEnd(g, 1, IT_W));
      // Need at least W iterations to enter SIMD loop, and no signed 32-bit overflow.
      checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc,
                        f->emitEnd(g, Op::Add, IT_W, IRFunc::zeroLoc, xInit, f->emitConstEnd(g, (i64)(W - 1), IT_W)),
                        oBoundIncl));
      checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc,
                        f->emitEnd(g, Op::Add, IT_W, IRFunc::zeroLoc, oBoundIncl, f->emitConstEnd(g, 1, IT_W)),
                        f->emitConstEnd(g, 0x7fffffffLL, IT_W)));

      Inst* kInitV = emitBoundVal(g, slowHdr, S.kInit);
      Inst* kBoundV = emitBoundVal(g, slowHdr, I.bound);
      Inst* kBoundIncl = I.isLe ? kBoundV : f->emitEnd(g, Op::Sub, IT_W, IRFunc::zeroLoc, kBoundV, f->emitConstEnd(g, 1, IT_W));
      checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc,
                        f->emitEnd(g, Op::Add, IT_W, IRFunc::zeroLoc, kBoundIncl, f->emitConstEnd(g, I.stepConst, IT_W)),
                        f->emitConstEnd(g, 0x7fffffffLL, IT_W)));

      if (S.needsMulRangeGuard) {
        // Guarantee no 32-bit int overflow in ij*(ij+1) and exact 53-bit IEEE-754 double representation.
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(g, 0, IT_W), xInit));
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, oBoundIncl, f->emitConstEnd(g, 20000, IT_W)));
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(g, 0, IT_W), kInitV));
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, kBoundIncl, f->emitConstEnd(g, 20000, IT_W)));
      } else if (S.needsIntRangeGuard) {
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(g, -0x3fffffffLL, IT_W), xInit));
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, oBoundIncl, f->emitConstEnd(g, 0x3fffffffLL, IT_W)));
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(g, -0x3fffffffLL, IT_W), kInitV));
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, kBoundIncl, f->emitConstEnd(g, 0x3fffffffLL, IT_W)));
      }

      // Check uniform inner-loop array bounds and non-aliasing against post-loop written arrays.
      std::unordered_map<int32_t, Inst*> innerArrPtrs;
      for (int32_t arrLoc : S.innerReadArrs) {
        Inst* arrV = emitLoadArrChecked(g, slowHdr, arrLoc, nullptr, 0);
        Inst* alen = f->emitEnd(g, Op::Load, IT_W, IRFunc::zeroLoc,
                                f->emitEnd(g, Op::Add, IT_W, IRFunc::zeroLoc, arrV, f->emitConstEnd(g, (i64)offsetof(JHeader, len), IT_W)));
        alen->size = 4;
        alen->sign = false;
        alen->tc = kTcArrLen;
        checkG(f->emitEnd(g, Op::LeS, IT_W, IRFunc::zeroLoc, f->emitConstEnd(g, 0, IT_W), kInitV));
        checkG(f->emitEnd(g, Op::LtS, IT_W, IRFunc::zeroLoc, kBoundIncl, alen));
        for (int32_t wArr : S.postWriteArrs) {
          if (wArr == arrLoc) {
            checkG(f->emitConstEnd(g, 0, IT_W));
          } else {
            Inst* wv = loadFrom(g, locSlot[(size_t)wArr * 3], IT_W);
            Inst* neq = f->emitEnd(g, Op::Ne, IT_W, IRFunc::zeroLoc, arrV, wv);
            neq->ptr = true;
            checkG(neq);
          }
        }
        innerArrPtrs[arrLoc] = f->emitEnd(g, Op::Add, IT_W, IRFunc::zeroLoc, arrV, f->emitConstEnd(g, (i64)sizeof(JHeader), IT_W));
      }

      // Check post-loop BCE array accesses via shared range-guard helper.
      std::vector<uint8_t> postBcePc = curBcePc;
      std::vector<uint8_t> postNoSextPc = curNoSextPc;
      if (O.updPc < len)
        postNoSextPc[O.updPc] = 1;
      if (!S.postBceAcc.empty()) {
        std::vector<ArrReq> preqs;
        for (const BceAccess& a : S.postBceAcc) {
          postBcePc[a.pc] = 1;
          bool found = false;
          for (ArrReq& pr : preqs)
            if (pr.arrLoc == a.arrLoc && pr.fieldOwner == a.fieldOwner && pr.fieldOff == a.fieldOff) {
              pr.minOff = std::min(pr.minOff, a.off);
              pr.maxOff = std::max(pr.maxOff, a.off);
              found = true;
            }
          if (!found)
            preqs.push_back({a.arrLoc, a.fieldOwner, a.fieldOff, true, a.off, a.off});
        }
        emitArrRangeGuards(g, slowHdr, preqs, xInit, oBoundIncl);
      }

      // 2. Load lane offset vector [0.0, 1.0, ..., W-1] directly from shared read-only ramp.
      Inst* vLaneOff = vmEmitVecRampF64(f, g, W);

      Block* vecOuterHdr = f->newBlock(nullptr);
      Block* vecPreB = f->newBlock(nullptr);
      Block* vecInnerHdr = f->newBlock(nullptr);
      Block* vecInnerBodyB = f->newBlock(nullptr);
      Block* vecInnerLatchB = S.hasEarlyExit ? f->newBlock(nullptr) : vecInnerBodyB;
      Block* vecPostB = f->newBlock(nullptr);
      irEmitBr(f, g, vecOuterHdr, IRFunc::zeroLoc);

      // 3. Outer SIMD header: if x + (W - 1) <= oBoundIncl run W lanes, else finish remainder in slowHdr!
      Inst* xBase = loadFrom(vecOuterHdr, locSlot[(size_t)O.ivLoc * 3], IT_W);
      Inst* xLast = f->emitEnd(vecOuterHdr, Op::Add, IT_W, IRFunc::zeroLoc, xBase, f->emitConstEnd(vecOuterHdr, (i64)(W - 1), IT_W));
      Inst* brOuter = irEmitCondBr(f, vecOuterHdr,
                                   f->emitEnd(vecOuterHdr, Op::LeS, IT_W, IRFunc::zeroLoc, xLast, oBoundIncl),
                                   vecPreB, slowHdr, IRFunc::zeroLoc);
      brOuter->aux = 950;

      // Helper for lowering bytecode sequences to IT_VF64 vectors.
      struct VVal {
        bool isVec = false;
        Inst* v = nullptr;       // IT_VF64 if isVec, else IT_W / IT_F64
        Inst* vecAlt = nullptr;  // optional IT_VF64 form for uniform kPhi
        JType ty = JT_DOUBLE;
        int32_t arrLoc = -1;
        bool isKLoc = false;
        bool hasConst = false;
        int64_t cval = 0;
      };
      auto toVec = [&](Block* b, const VVal& x) -> Inst* {
        if (x.isVec)
          return x.v;
        if (x.vecAlt)
          return x.vecAlt;
        if (x.ty == JT_DOUBLE)
          return f->emitEnd(b, Op::VSplat, IT_VF64, IRFunc::zeroLoc, x.v);
        Inst* fd = f->emitEnd(b, Op::IToF, IT_F64, IRFunc::zeroLoc, x.v);
        fd->sign = true;
        return f->emitEnd(b, Op::VSplat, IT_VF64, IRFunc::zeroLoc, fd);
      };
      auto vecLowerSeq = [&](auto&& selfV, Block* b, const JClass& curCls, const uint8_t* bc, size_t startPc, size_t endPc,
                             std::vector<VVal>& locV, bool inInner, int inlDepth,
                             Inst* vX, Inst* kPhi, Inst* vkPhi,
                             VVal* retOut, VVal* cmpLhs, VVal* cmpRhs) -> bool {
        std::vector<VVal> vstk;
        auto vPop = [&]() -> VVal {
          VVal r = vstk.back();
          vstk.pop_back();
          return r;
        };
        for (size_t pc = startPc; pc < endPc;) {
          uint8_t op = bc[pc];
          size_t nxt = pc + instrLen(bc, pc);
          if (op == 0x00) {
          } else if (op >= 0x02 && op <= 0x08) {
            int64_t cv = (int32_t)op - 3;
            vstk.push_back({false, f->emitConstEnd(b, cv, IT_W), nullptr, JT_INT, -1, false, true, cv});
          } else if (op == 0x0e || op == 0x0f) {
            vstk.push_back({false, mkDConst(b, (double)(op - 0x0e)), nullptr, JT_DOUBLE});
          } else if (op == 0x10 || op == 0x11) {
            int64_t cv = op == 0x10 ? (int8_t)bc[pc + 1] : rdS2(bc, pc + 1);
            vstk.push_back({false, f->emitConstEnd(b, cv, IT_W), nullptr, JT_INT, -1, false, true, cv});
          } else if (op >= 0x12 && op <= 0x14) {
            uint16_t ci = op == 0x12 ? bc[pc + 1] : rdU2(bc, pc + 1);
            const CpEntry& ce = curCls.cp[ci];
            if (ce.tag == CP_Integer)
              vstk.push_back({false, f->emitConstEnd(b, (int32_t)ce.i64, IT_W), nullptr, JT_INT, -1, false, true, (int32_t)ce.i64});
            else
              vstk.push_back({false, mkDConst(b, ce.f64), nullptr, JT_DOUBLE});
          } else if (op == 0x15 || (op >= 0x1a && op <= 0x1d) || (op == 0xc4 && bc[pc + 1] == 0x15)) {
            size_t l = op == 0x15 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x1a));
            if (inlDepth == 0 && (int32_t)l == O.ivLoc)
              vstk.push_back({true, vX, nullptr, JT_INT});
            else if (inlDepth == 0 && inInner && (int32_t)l == I.ivLoc)
              vstk.push_back({false, kPhi, vkPhi, JT_INT, -1, true});
            else if (inlDepth == 0 && !locV[l].v)
              vstk.push_back({false, loadFrom(b, locSlot[l * 3], IT_W), nullptr, JT_INT});
            else
              vstk.push_back(locV[l]);
          } else if (op == 0x18 || (op >= 0x26 && op <= 0x29) || (op == 0xc4 && bc[pc + 1] == 0x18)) {
            size_t l = op == 0x18 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x26));
            if (inlDepth == 0 && !locV[l].v)
              vstk.push_back({false, loadFrom(b, locSlot[l * 3 + 2], IT_F64), nullptr, JT_DOUBLE});
            else
              vstk.push_back(locV[l]);
          } else if (op == 0x19 || (op >= 0x2a && op <= 0x2d) || (op == 0xc4 && bc[pc + 1] == 0x19)) {
            size_t l = op == 0x19 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x2a));
            vstk.push_back({false, nullptr, nullptr, JT_REF, (int32_t)l});
          } else if (op == 0x36 || (op >= 0x3b && op <= 0x3e) || (op == 0xc4 && bc[pc + 1] == 0x36)) {
            size_t l = op == 0x36 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x3b));
            locV[l] = vPop();
          } else if (op == 0x39 || (op >= 0x47 && op <= 0x4a) || (op == 0xc4 && bc[pc + 1] == 0x39)) {
            size_t l = op == 0x39 ? bc[pc + 1] : (op == 0xc4 ? rdU2(bc, pc + 2) : (size_t)(op - 0x47));
            locV[l] = vPop();
          } else if (op == 0x31) {
            VVal idxV = vPop(), arrV = vPop();
            Inst* base = innerArrPtrs[arrV.arrLoc];
            Inst* disp = f->emitEnd(b, Op::Shl, IT_W, IRFunc::zeroLoc, idxV.v, f->emitConstEnd(b, 3, IT_W));
            Inst* ld = f->emitEnd(b, Op::Load, IT_F64, IRFunc::zeroLoc, f->emitEnd(b, Op::Add, IT_W, IRFunc::zeroLoc, base, disp));
            ld->size = 8;
            ld->tc = (u8)(kTcArrBase + 3);
            vstk.push_back({false, ld, nullptr, JT_DOUBLE});
          } else if (op == 0x59) {
            vstk.push_back(vstk.back());
          } else if (op == 0x57) {
            vPop();
          } else if (op == 0x5f) {
            std::swap(vstk[vstk.size() - 1], vstk[vstk.size() - 2]);
          } else if (op == 0x63 || op == 0x67 || op == 0x6b || op == 0x6f) {
            Op dop = op == 0x63 ? Op::FAdd : op == 0x67 ? Op::FSub
                                         : op == 0x6b   ? Op::FMul
                                                        : Op::FDiv;
            VVal rhs = vPop(), lhs = vPop();
            if (lhs.isVec || rhs.isVec)
              vstk.push_back({true, f->emitEnd(b, dop, IT_VF64, IRFunc::zeroLoc, toVec(b, lhs), toVec(b, rhs)), nullptr, JT_DOUBLE});
            else
              vstk.push_back({false, f->emitEnd(b, dop, IT_F64, IRFunc::zeroLoc, lhs.v, rhs.v), nullptr, JT_DOUBLE});
          } else if (op == 0x77) {
            VVal a = vPop();
            if (a.isVec)
              vstk.push_back({true, f->emitEnd(b, Op::FNeg, IT_VF64, IRFunc::zeroLoc, a.v), nullptr, JT_DOUBLE});
            else
              vstk.push_back({false, f->emitEnd(b, Op::FNeg, IT_F64, IRFunc::zeroLoc, a.v), nullptr, JT_DOUBLE});
          } else if (op == 0x60 || op == 0x64 || op == 0x68 || op == 0x6c) {
            VVal rhs = vPop(), lhs = vPop();
            if (lhs.isVec || rhs.isVec) {
              if (op == 0x6c) {
                // Exact division of proven-even integer vector by 2 -> multiply by 0.5!
                Inst* half = f->emitEnd(b, Op::VSplat, IT_VF64, IRFunc::zeroLoc, mkDConst(b, 0.5));
                vstk.push_back({true, f->emitEnd(b, Op::FMul, IT_VF64, IRFunc::zeroLoc, toVec(b, lhs), half), nullptr, JT_INT});
              } else {
                Op fop = op == 0x60 ? Op::FAdd : op == 0x64 ? Op::FSub
                                                            : Op::FMul;
                vstk.push_back({true, f->emitEnd(b, fop, IT_VF64, IRFunc::zeroLoc, toVec(b, lhs), toVec(b, rhs)), nullptr, JT_INT});
              }
            } else {
              Op iop = op == 0x60 ? Op::Add : op == 0x64 ? Op::Sub
                                          : op == 0x68   ? Op::Mul
                                                         : Op::DivS;
              Inst* r = ext(b, Op::SExt, f->emitEnd(b, iop, IT_W, IRFunc::zeroLoc, lhs.v, rhs.v), 32);
              vstk.push_back({false, r, nullptr, JT_INT});
            }
          } else if (op == 0x74) {
            VVal a = vPop();
            if (a.isVec)
              vstk.push_back({true, f->emitEnd(b, Op::FNeg, IT_VF64, IRFunc::zeroLoc, a.v), nullptr, JT_INT});
            else
              vstk.push_back({false, ext(b, Op::SExt, f->emitEnd(b, Op::Neg, IT_W, IRFunc::zeroLoc, a.v), 32), nullptr, JT_INT});
          } else if (op == 0x87) {
            VVal a = vPop();
            if (a.isVec)
              vstk.push_back({true, a.v, nullptr, JT_DOUBLE});
            else if (a.vecAlt)
              vstk.push_back({true, a.vecAlt, nullptr, JT_DOUBLE});
            else {
              Inst* fd = f->emitEnd(b, Op::IToF, IT_F64, IRFunc::zeroLoc, a.v);
              fd->sign = true;
              vstk.push_back({false, fd, nullptr, JT_DOUBLE});
            }
          } else if (op == 0x84 || op == 0xa7) {
          } else if ((op == 0x97 || op == 0x98) && inlDepth == 0 && inInner && S.hasEarlyExit) {
            *cmpRhs = vPop();
            *cmpLhs = vPop();
            vstk.push_back({false, nullptr, nullptr, JT_INT});
          } else if (op >= 0x9b && op <= 0x9e && inlDepth == 0 && inInner && S.hasEarlyExit) {
            vPop();
          } else if (op == 0xb8) {
            std::string cn, mn, md;
            curCls.memberRef(rdU2(bc, pc + 1), cn, mn, md);
            if ((cn == "java/lang/Math" || cn == "java/lang/StrictMath") && (mn == "sqrt" || mn == "abs") && md == "(D)D") {
              VVal a = vPop();
              Op mop = mn == "sqrt" ? Op::FSqrt : Op::FAbs;
              if (a.isVec)
                vstk.push_back({true, f->emitEnd(b, mop, IT_VF64, IRFunc::zeroLoc, a.v), nullptr, JT_DOUBLE});
              else
                vstk.push_back({false, f->emitEnd(b, mop, IT_F64, IRFunc::zeroLoc, a.v), nullptr, JT_DOUBLE});
            } else {
              JClass* hc = rt.resolveClass(cn);
              JMethod* hm = hc ? rt.findMethod(hc, mn, md) : nullptr;
              std::vector<VVal> hLocs(hm->maxLocals + 2);
              std::vector<VVal> hArgs(hm->params.size());
              for (size_t k = hArgs.size(); k--;)
                hArgs[k] = vPop();
              size_t sl = 0;
              for (size_t k = 0; k < hm->params.size(); k++) {
                hLocs[sl] = hArgs[k];
                sl += isCat2(hm->params[k]) ? 2 : 1;
              }
              VVal hRet;
              if (!selfV(selfV, b, *hm->owner, hm->code.data(), 0, hm->code.size(), hLocs, inInner, inlDepth + 1, vX, kPhi, vkPhi, &hRet, nullptr, nullptr))
                return false;
              vstk.push_back(hRet);
            }
          } else if ((op == 0xaf || op == 0xac) && inlDepth > 0) {
            if (retOut)
              *retOut = vPop();
            return true;
          } else {
            return false;
          }
          pc = nxt;
        }
        return inlDepth == 0;
      };

      // 4. Vector pre-inner block: compute v_x = xBase + [0..W-1] and initial vector locals.
      Inst* xF64 = f->emitEnd(vecPreB, Op::IToF, IT_F64, IRFunc::zeroLoc, xBase);
      xF64->sign = true;
      Inst* vX = f->emitEnd(vecPreB, Op::FAdd, IT_VF64, IRFunc::zeroLoc,
                            f->emitEnd(vecPreB, Op::VSplat, IT_VF64, IRFunc::zeroLoc, xF64), vLaneOff);
      std::vector<VVal> preLocs(m.maxLocals + 2);
      for (size_t pb : S.preBlks) {
        size_t endPc = pb + 1 < nBlk ? blkPc[pb + 1] : len;
        if (!vecLowerSeq(vecLowerSeq, vecPreB, cls, code, blkPc[pb], endPc, preLocs, false, 0, vX, nullptr, nullptr, nullptr, nullptr, nullptr))
          return false;
      }
      Inst* vkInit = nullptr;
      Inst* vKStep = nullptr;
      if (S.innerUsesKAsF64) {
        Inst* kf = f->emitEnd(vecPreB, Op::IToF, IT_F64, IRFunc::zeroLoc, kInitV);
        kf->sign = true;
        vkInit = f->emitEnd(vecPreB, Op::VSplat, IT_VF64, IRFunc::zeroLoc, kf);
        vKStep = f->emitEnd(vecPreB, Op::VSplat, IT_VF64, IRFunc::zeroLoc, mkDConst(vecPreB, (double)I.stepConst));
      }
      std::vector<Inst*> initVecD(S.vecDLocs.size(), nullptr);
      for (size_t vi = 0; vi < S.vecDLocs.size(); vi++)
        initVecD[vi] = toVec(vecPreB, preLocs[(size_t)S.vecDLocs[vi]]);
      Inst* activeInit = nullptr;
      if (S.hasEarlyExit) {
        Inst* vz = f->emitEnd(vecPreB, Op::VSplat, IT_VF64, IRFunc::zeroLoc, mkDConst(vecPreB, 0.0));
        activeInit = f->emitEnd(vecPreB, Op::FEq, IT_VF64, IRFunc::zeroLoc, vz, vz);
      }
      irEmitBr(f, vecPreB, vecInnerHdr, IRFunc::zeroLoc);

      // 5. Vector inner loop header: emit Phis (pred 0 = vecPreB, pred 1 = vecInnerLatchB).
      Inst* kPhi = f->emitEnd(vecInnerHdr, Op::Phi, IT_W);
      addArg(kPhi, kInitV);
      Inst* vkPhi = nullptr;
      if (S.innerUsesKAsF64) {
        vkPhi = f->emitEnd(vecInnerHdr, Op::Phi, IT_VF64);
        addArg(vkPhi, vkInit);
      }
      std::vector<Inst*> vecDPhis(S.vecDLocs.size(), nullptr);
      for (size_t vi = 0; vi < S.vecDLocs.size(); vi++) {
        vecDPhis[vi] = f->emitEnd(vecInnerHdr, Op::Phi, IT_VF64);
        addArg(vecDPhis[vi], initVecD[vi]);
      }
      Inst* activePhi = nullptr;
      if (S.hasEarlyExit) {
        activePhi = f->emitEnd(vecInnerHdr, Op::Phi, IT_VF64);
        addArg(activePhi, activeInit);
      }
      Inst* kCond = f->emitEnd(vecInnerHdr, I.isLe ? Op::LeS : Op::LtS, IT_W, IRFunc::zeroLoc, kPhi, kBoundV);
      Inst* brInner = irEmitCondBr(f, vecInnerHdr, kCond, vecInnerBodyB, vecPostB, IRFunc::zeroLoc);
      brInner->aux = 950;

      // 6. Vector inner loop body.
      std::vector<VVal> bodyLocs = preLocs;
      for (size_t vi = 0; vi < S.vecDLocs.size(); vi++)
        bodyLocs[(size_t)S.vecDLocs[vi]] = {true, vecDPhis[vi], nullptr, JT_DOUBLE};
      VVal cmpLhs, cmpRhs;
      for (size_t ib : S.iBodyBlks) {
        size_t endPc = ib + 1 < nBlk ? blkPc[ib + 1] : len;
        if (!vecLowerSeq(vecLowerSeq, vecInnerBodyB, cls, code, blkPc[ib], endPc, bodyLocs, true, 0, vX, kPhi, vkPhi, nullptr, &cmpLhs, &cmpRhs))
          return false;
      }
      std::vector<Inst*> nextVecD(S.vecDLocs.size(), nullptr);
      for (size_t vi = 0; vi < S.vecDLocs.size(); vi++) {
        Inst* nv = toVec(vecInnerBodyB, bodyLocs[(size_t)S.vecDLocs[vi]]);
        if (S.hasEarlyExit && !S.liveOutDLocs.empty()) {
          // Blend live-out values on active lanes so inactive lanes keep their value from their exit iteration.
          Inst* keep = f->emitEnd(vecInnerBodyB, Op::And, IT_VF64, IRFunc::zeroLoc, activePhi, nv);
          Inst* old = f->emitEnd(vecInnerBodyB, Op::And, IT_VF64, IRFunc::zeroLoc,
                                 f->emitEnd(vecInnerBodyB, Op::Not, IT_VF64, IRFunc::zeroLoc, activePhi), vecDPhis[vi]);
          nv = f->emitEnd(vecInnerBodyB, Op::Or, IT_VF64, IRFunc::zeroLoc, keep, old);
        }
        nextVecD[vi] = nv;
      }

      Inst* activeNext = nullptr;
      if (S.hasEarlyExit) {
        Inst* vl = toVec(vecInnerBodyB, cmpLhs);
        Inst* vr = toVec(vecInnerBodyB, cmpRhs);
        // Normalize brOp to "continue (NOT break)" op: lt(0x9b)<->ge(0x9c), gt(0x9d)<->le(0x9e).
        uint8_t contOp = S.breakOnTaken ? (uint8_t)(S.brOp == 0x9b ? 0x9c : S.brOp == 0x9c ? 0x9b
                                                                        : S.brOp == 0x9d   ? 0x9e
                                                                                           : 0x9d)
                                        : S.brOp;
        bool isG = (S.cmpOp == 0x98);
        Inst* stillIn = nullptr;
        if (!isG) {
          if (contOp == 0x9d)
            stillIn = f->emitEnd(vecInnerBodyB, Op::FLt, IT_VF64, IRFunc::zeroLoc, vr, vl);
          else if (contOp == 0x9c)
            stillIn = f->emitEnd(vecInnerBodyB, Op::FLe, IT_VF64, IRFunc::zeroLoc, vr, vl);
          else if (contOp == 0x9b)
            stillIn = f->emitEnd(vecInnerBodyB, Op::Not, IT_VF64, IRFunc::zeroLoc,
                                 f->emitEnd(vecInnerBodyB, Op::FLe, IT_VF64, IRFunc::zeroLoc, vr, vl));
          else
            stillIn = f->emitEnd(vecInnerBodyB, Op::Not, IT_VF64, IRFunc::zeroLoc,
                                 f->emitEnd(vecInnerBodyB, Op::FLt, IT_VF64, IRFunc::zeroLoc, vr, vl));
        } else {
          if (contOp == 0x9b)
            stillIn = f->emitEnd(vecInnerBodyB, Op::FLt, IT_VF64, IRFunc::zeroLoc, vl, vr);
          else if (contOp == 0x9e)
            stillIn = f->emitEnd(vecInnerBodyB, Op::FLe, IT_VF64, IRFunc::zeroLoc, vl, vr);
          else if (contOp == 0x9d)
            stillIn = f->emitEnd(vecInnerBodyB, Op::Not, IT_VF64, IRFunc::zeroLoc,
                                 f->emitEnd(vecInnerBodyB, Op::FLe, IT_VF64, IRFunc::zeroLoc, vl, vr));
          else
            stillIn = f->emitEnd(vecInnerBodyB, Op::Not, IT_VF64, IRFunc::zeroLoc,
                                 f->emitEnd(vecInnerBodyB, Op::FLt, IT_VF64, IRFunc::zeroLoc, vl, vr));
        }
        activeNext = f->emitEnd(vecInnerBodyB, Op::And, IT_VF64, IRFunc::zeroLoc, activePhi, stillIn);
        Inst* notAct = f->emitEnd(vecInnerBodyB, Op::Not, IT_VF64, IRFunc::zeroLoc, activeNext);
        Inst* allDone = f->emitEnd(vecInnerBodyB, Op::VAll, IT_W, IRFunc::zeroLoc, notAct);
        Inst* brEarly = irEmitCondBr(f, vecInnerBodyB, allDone, vecPostB, vecInnerLatchB, IRFunc::zeroLoc);
        brEarly->aux = 50;
      }

      // Wire inner latch -> vecInnerHdr (pred 1).
      Inst* kNext = f->emitEnd(vecInnerLatchB, Op::Add, IT_W, IRFunc::zeroLoc, kPhi, f->emitConstEnd(vecInnerLatchB, I.stepConst, IT_W));
      addArg(kPhi, kNext);
      if (S.innerUsesKAsF64) {
        Inst* vkNext = f->emitEnd(vecInnerLatchB, Op::FAdd, IT_VF64, IRFunc::zeroLoc, vkPhi, vKStep);
        addArg(vkPhi, vkNext);
      }
      for (size_t vi = 0; vi < S.vecDLocs.size(); vi++)
        addArg(vecDPhis[vi], nextVecD[vi]);
      if (S.hasEarlyExit)
        addArg(activePhi, activeNext);
      irEmitBr(f, vecInnerLatchB, vecInnerHdr, IRFunc::zeroLoc);

      // 7. Vector post-inner block: store live-out vectors to W*8-byte slots & run W unrolled scalar post-inner lanes.
      Inst* activeOut = nullptr;
      if (S.hasEarlyExit) {
        activeOut = f->emitEnd(vecPostB, Op::Phi, IT_VF64);
        addArg(activeOut, activePhi);   // pred 0 = vecInnerHdr
        addArg(activeOut, activeNext);  // pred 1 = vecInnerBodyB
      }
      std::unordered_map<int32_t, Inst*> liveOutSlots;
      for (int32_t dl : S.liveOutDLocs) {
        Inst* outVec = nullptr;
        int vIdx = -1;
        for (size_t vi = 0; vi < S.vecDLocs.size(); vi++)
          if (S.vecDLocs[vi] == dl)
            vIdx = (int)vi;
        if (vIdx >= 0) {
          if (S.hasEarlyExit) {
            outVec = f->emitEnd(vecPostB, Op::Phi, IT_VF64);
            addArg(outVec, vecDPhis[(size_t)vIdx]);
            addArg(outVec, nextVecD[(size_t)vIdx]);
          } else {
            outVec = vecDPhis[(size_t)vIdx];
          }
        } else {
          outVec = toVec(vecPreB, preLocs[(size_t)dl]);
        }
        Inst* sl = mkSlot(W * 8, W * 8);
        Inst* vst = f->emitEnd(vecPostB, Op::VStore, IT_VOID, IRFunc::zeroLoc, sl, outVec, f->emitConstEnd(vecPostB, (i64)W, IT_W));
        vst->size = 8;
        liveOutSlots[dl] = sl;
      }
      Inst* activeSlot = nullptr;
      if (S.hasEarlyExit && S.flagLoc >= 0) {
        activeSlot = mkSlot(W * 8, W * 8);
        Inst* vst = f->emitEnd(vecPostB, Op::VStore, IT_VOID, IRFunc::zeroLoc, activeSlot, activeOut, f->emitConstEnd(vecPostB, (i64)W, IT_W));
        vst->size = 8;
      }

      // Compact epilogue loop over lanes 0..W-1 (single copy of S.postBlks instead of W-way unroll).
      Inst* laneSlot = mkValSlot(0);
      storeTo(vecPostB, laneSlot, f->emitConstEnd(vecPostB, 0, IT_W));
      Block* laneHdr = f->newBlock(nullptr);
      Block* laneLatch = f->newBlock(nullptr);
      std::vector<Block*> postCopy(nBlk, nullptr);
      for (size_t pb : S.postBlks)
        postCopy[pb] = f->newBlock(nullptr);
      irEmitBr(f, vecPostB, laneHdr, IRFunc::zeroLoc);

      Inst* laneIdx = loadFrom(laneHdr, laneSlot, IT_W);
      Inst* laneByteOff = f->emitEnd(laneHdr, Op::Shl, IT_W, IRFunc::zeroLoc, laneIdx, f->emitConstEnd(laneHdr, 3, IT_W));
      if (activeSlot) {
        Inst* p = f->emitEnd(laneHdr, Op::Add, IT_W, IRFunc::zeroLoc, activeSlot, laneByteOff);
        Inst* mv = f->emitEnd(laneHdr, Op::Load, IT_W, IRFunc::zeroLoc, p);
        mv->size = 8;
        Inst* fv = f->emitEnd(laneHdr, Op::Select, IT_W, IRFunc::zeroLoc,
                              f->emitEnd(laneHdr, Op::Eq, IT_W, IRFunc::zeroLoc, mv, f->emitConstEnd(laneHdr, 0, IT_W)),
                              f->emitConstEnd(laneHdr, S.flagExitVal, IT_W), f->emitConstEnd(laneHdr, S.flagInitVal, IT_W));
        storeTo(laneHdr, locSlot[(size_t)S.flagLoc * 3], fv);
      }
      for (int32_t dl : S.liveOutDLocs) {
        Inst* p = f->emitEnd(laneHdr, Op::Add, IT_W, IRFunc::zeroLoc, liveOutSlots[dl], laneByteOff);
        Inst* dv = f->emitEnd(laneHdr, Op::Load, IT_F64, IRFunc::zeroLoc, p);
        dv->size = 8;
        storeTo(laneHdr, locSlot[(size_t)dl * 3 + 2], dv);
      }
      irEmitBr(f, laneHdr, postCopy[S.iExit], IRFunc::zeroLoc);

      std::vector<Block*> laneTgt = outerTgt;
      for (size_t pb : S.postBlks)
        laneTgt[pb] = postCopy[pb];
      laneTgt[O.hdr] = laneLatch;
      for (size_t pb : S.postBlks)
        if (!lowerOneBlock(pb, postCopy[pb], laneTgt, postBcePc, curNullPc, postNoSextPc))
          return false;

      Inst* nextLane = f->emitEnd(laneLatch, Op::Add, IT_W, IRFunc::zeroLoc, loadFrom(laneLatch, laneSlot, IT_W), f->emitConstEnd(laneLatch, 1, IT_W));
      storeTo(laneLatch, laneSlot, nextLane);
      vmEmitCondBrProb(f, laneLatch, f->emitEnd(laneLatch, Op::LtS, IT_W, IRFunc::zeroLoc, nextLane, f->emitConstEnd(laneLatch, (i64)W, IT_W)),
                       laneHdr, vecOuterHdr, VM_PROB_LOOP);
      return true;
    };

    size_t clonedBlocks = 0;
    static constexpr size_t kMaxClonedBlocks = 96;
    auto lowerRegion = [&](auto&& self, const std::vector<size_t>& regBlks, const std::vector<uint8_t>& inReg,
                           const std::vector<Block*>& curBlks, const std::vector<Block*>& parentTgt,
                           const std::vector<uint8_t>& curBcePc, const std::vector<uint8_t>& curNullPc,
                           const std::vector<uint8_t>& curNoSextPc, int depth, bool isRoot) -> bool {
      // At root level, select non-overlapping Outer-Loop Lockstep SIMD loops first!
      std::vector<size_t> selSimd;
      std::vector<uint8_t> simdClaimed(nBlk, 0);
      if (isRoot && !simdLoops.empty()) {
        for (size_t si = 0; si < simdLoops.size(); si++) {
          const BceLoop& O = allCountedLoops[simdLoops[si].outerIdx];
          bool overlap = false;
          for (size_t b : O.body)
            if (simdClaimed[b])
              overlap = true;
          if (!overlap) {
            selSimd.push_back(si);
            for (size_t b : O.body)
              simdClaimed[b] = 1;
          }
        }
      }

      // Select outermost eligible BCE loops strictly inside this region (not overlapping selected SIMD loops).
      std::vector<size_t> selLoops;
      if (depth < 3 && clonedBlocks < kMaxClonedBlocks) {
        for (size_t li = 0; li < bceLoops.size(); li++) {
          const BceLoop& L = bceLoops[li];
          if (!isRoot && L.body.size() >= regBlks.size())
            continue;
          bool subset = true;
          for (size_t b : L.body)
            if (!inReg[b] || simdClaimed[b]) {
              subset = false;
              break;
            }
          if (!subset)
            continue;
          // Ensure L has at least one check not already eliminated.
          bool addsWork = false;
          for (const BceAccess& a : L.bceAcc)
            if (!curBcePc[a.pc])
              addsWork = true;
          for (const NullAccess& na : L.nullAcc)
            if (!curBcePc[na.pc] && !curNullPc[na.pc])
              addsWork = true;
          if (!addsWork)
            continue;
          // Keep only outermost eligible loops at this level.
          bool enclosed = false;
          for (size_t lj = 0; lj < bceLoops.size(); lj++) {
            if (lj == li || bceLoops[lj].body.size() <= L.body.size())
              continue;
            if (!isRoot && bceLoops[lj].body.size() >= regBlks.size())
              continue;
            bool jSub = true;
            for (size_t b : bceLoops[lj].body)
              if (!inReg[b] || simdClaimed[b]) {
                jSub = false;
                break;
              }
            if (jSub && bceLoops[lj].inLoop[L.hdr]) {
              enclosed = true;
              break;
            }
          }
          if (!enclosed && clonedBlocks + L.body.size() <= kMaxClonedBlocks) {
            selLoops.push_back(li);
            clonedBlocks += L.body.size();
          }
        }
      }

      std::vector<Block*> outerTgt = parentTgt;
      for (size_t b : regBlks)
        outerTgt[b] = curBlks[b];

      std::vector<Block*> simdGuards(selSimd.size(), nullptr);
      std::vector<int> blkSelSimd(nBlk, -1);
      for (size_t si = 0; si < selSimd.size(); si++) {
        const BceLoop& O = allCountedLoops[simdLoops[selSimd[si]].outerIdx];
        simdGuards[si] = f->newBlock(nullptr);
        outerTgt[O.hdr] = simdGuards[si];
        for (size_t b : O.body)
          blkSelSimd[b] = (int)si;
      }

      std::vector<std::vector<Block*>> fastMaps(selLoops.size());
      std::vector<int> blkSelLoop(nBlk, -1);
      for (size_t si = 0; si < selLoops.size(); si++) {
        const BceLoop& L = bceLoops[selLoops[si]];
        fastMaps[si].assign(nBlk, nullptr);
        for (size_t b : L.body) {
          fastMaps[si][b] = f->newBlock(nullptr);
          blkSelLoop[b] = (int)si;
        }
        Block* guardB = emitBceGuard(L, fastMaps[si][L.hdr], curBlks[L.hdr]);
        outerTgt[L.hdr] = guardB;
      }

      if (isRoot)
        irEmitBr(f, entry, outerTgt[0], IRFunc::zeroLoc);

      for (size_t b : regBlks) {
        if (blkSelSimd[b] >= 0) {
          // Scalar fallback & remainder loop for selected SIMD outer loop.
          const BceLoop& O = allCountedLoops[simdLoops[selSimd[(size_t)blkSelSimd[b]]].outerIdx];
          std::vector<Block*> slowTgt = outerTgt;
          for (size_t lb : O.body)
            slowTgt[lb] = curBlks[lb];
          if (!lowerOneBlock(b, curBlks[b], slowTgt, curBcePc, curNullPc, curNoSextPc))
            return false;
        } else if (blkSelLoop[b] < 0) {
          if (!lowerOneBlock(b, curBlks[b], outerTgt, curBcePc, curNullPc, curNoSextPc))
            return false;
        } else {
          // Slow copy of selected loop: internal edges stay in slow copy, external exits use outerTgt.
          const BceLoop& L = bceLoops[selLoops[(size_t)blkSelLoop[b]]];
          std::vector<Block*> slowTgt = outerTgt;
          for (size_t lb : L.body)
            slowTgt[lb] = curBlks[lb];
          if (!lowerOneBlock(b, curBlks[b], slowTgt, curBcePc, curNullPc, curNoSextPc))
            return false;
        }
      }

      for (size_t si = 0; si < selSimd.size(); si++) {
        const SimdOuterLoop& S = simdLoops[selSimd[si]];
        const BceLoop& O = allCountedLoops[S.outerIdx];
        simdOuterCount++;
        if (!emitSimdOuterLoop(S, simdGuards[si], curBlks[O.hdr], outerTgt, curBcePc, curNullPc, curNoSextPc))
          return false;
      }

      for (size_t si = 0; si < selLoops.size(); si++) {
        const BceLoop& L = bceLoops[selLoops[si]];
        bceLoopCount++;
        std::vector<uint8_t> fBce = curBcePc;
        std::vector<uint8_t> fNull = curNullPc;
        std::vector<uint8_t> fNoSext = curNoSextPc;
        for (const BceAccess& a : L.bceAcc)
          fBce[a.pc] = 1;
        for (const NullAccess& na : L.nullAcc)
          fNull[na.pc] = 1;
        if (L.updPc < len)
          fNoSext[L.updPc] = 1;
        if (L.upd2Pc < len)
          fNoSext[L.upd2Pc] = 1;
        if (!self(self, L.body, L.inLoop, fastMaps[si], outerTgt, fBce, fNull, fNoSext, depth + 1, false))
          return false;
      }
      return true;
    };

    std::vector<size_t> allBlks;
    for (size_t bi = 0; bi < nBlk; bi++)
      if (visited[bi])
        allBlks.push_back(bi);
    std::vector<uint8_t> emptyPc(len, 0);
    return lowerRegion(lowerRegion, allBlks, visited, rirBlk, rirBlk, emptyPc, emptyPc, emptyPc, 0, true);
  }

  bool compile(JvmRuntime& rt, bool verifyIr, bool dumpIr) {
    std::unique_ptr<Target> T = vmMakeHostTarget(true);
    if (!T)
      return fprintf(stderr, "jvm: host target not supported for JIT\n"), false;
    vmInitModule(M, *T);
    simdF64Lanes = vmSimdF64Lanes(*T, VC_FLOAT | VC_CMP | VC_LT | VC_LOGIC);

    // Pre-scan all LambdaMetafactory invokedynamic sites so CHA/PIC sees every lambda!
    size_t nLoaded = rt.classes.size();
    for (size_t ci = 0; ci < nLoaded; ci++) {
      JClass* c = rt.classes[ci].get();
      if (c->isBuiltin || c->lambdaInfo)
        continue;
      for (const JMethod& m : c->methods) {
        const uint8_t* code = m.code.data();
        for (size_t pc = 0, clen = m.code.size(); pc < clen; pc += instrLen(code, pc))
          if (code[pc] == 0xba)
            rt.getOrCreateLambdaInfo(*c, rdU2(code, pc + 1));
      }
    }

    // Register all eligible user methods into ONE IRModule so RIR can inline across classes.
    // Host helpers are registered lazily on demand during lowering.
    for (auto& c : rt.classes) {
      if (c->isBuiltin || c->lambdaInfo)
        continue;
      for (auto& m : c->methods) {
        if (m.code.empty())
          continue;
        m.symName = c->name + "$" + m.name + "$" + m.desc;
        IRFunc* f = vmAddIRFunc(M, m.symName.c_str(), toIRType(m.ret), {}, true);
        if (!m.isStatic)
          f->paramTy.push(IT_W);
        for (JType p : m.params)
          f->paramTy.push(toIRType(p));
        f->nparams = f->paramTy.n;
        m.irFuncIdx = f->index;
      }
    }

    // Lower each method; any method that cannot be lowered cleanly falls back to interpreter.
    for (size_t ci = 0; ci < rt.classes.size(); ci++) {
      JClass* c = rt.classes[ci].get();
      if (c->isBuiltin)
        continue;
      for (auto& m : c->methods) {
        if (m.irFuncIdx == ~0u)
          continue;
        IRFunc* f = M.funcs[m.irFuncIdx];
        if (!lowerMethod(rt, *c, m, f)) {
          releaseBody(f);
          f->exported = false;
          m.irFuncIdx = ~0u;
        }
      }
    }

    CompileOptions opt;
    opt.optLevel = 3;
    opt.contract = false;   // strict Java IEEE-754 (no FMA contraction)
    opt.assoc = 0;          // strict Java float sum order
    opt.mathErrno = false;  // direct hardware sqrtsd
    opt.strictAlias = 1;
    opt.verifyIr = verifyIr;
    opt.dumpIr = dumpIr;
    StrBuf err;
    if (!jitCompileIR(M, *T, opt, img, obj, &err, &hostSyms))
      return fprintf(stderr, "jvm: jitCompileIR failed: %s\n", err.c_str()), false;
    for (auto& c : rt.classes)
      for (auto& m : c->methods)
        if (m.irFuncIdx != ~0u)
          m.jitFn = img.lookup(obj, m.symName.c_str());
    rt.jitEnabled = true;
    return true;
  }
};

static void initRuntimeStreams(JvmRuntime& rt) {
  gRt = &rt;
  gSystemOut = jvmNewObjRaw(rt.clsPrintStream);
  gSystemErr = jvmNewObjRaw(rt.clsPrintStream);
  gSystemIn = jvmNewObjRaw(rt.clsFileInputStream);
  fpField(gSystemIn) = stdin;
  auto setStatRef = [&](JClass* c, const char* nm, JHeader* v) {
    if (JField* f = rt.findField(c, nm))
      c->statics[f->offset] = (uint64_t)(uintptr_t)v;
  };
  setStatRef(rt.clsInteger, "TYPE", jvmClassObj(rt.clsPrimInt));
  setStatRef(rt.clsLong, "TYPE", jvmClassObj(rt.clsPrimLong));
  setStatRef(rt.clsDouble, "TYPE", jvmClassObj(rt.clsPrimDouble));
  setStatRef(rt.clsFloat, "TYPE", jvmClassObj(rt.clsPrimFloat));
  setStatRef(rt.clsBoolean, "TYPE", jvmClassObj(rt.clsPrimBool));
  setStatRef(rt.clsCharacter, "TYPE", jvmClassObj(rt.clsPrimChar));
  setStatRef(rt.clsByte, "TYPE", jvmClassObj(rt.clsPrimByte));
  setStatRef(rt.clsShort, "TYPE", jvmClassObj(rt.clsPrimShort));
  setStatRef(rt.clsVoid, "TYPE", jvmClassObj(rt.clsPrimVoid));
  setStatRef(rt.clsBigInteger, "ZERO", jvmBigIntValueOf(0));
  setStatRef(rt.clsBigInteger, "ONE", jvmBigIntValueOf(1));
  setStatRef(rt.clsBigInteger, "TEN", jvmBigIntValueOf(10));
  setStatRef(rt.clsBigDecimal, "ZERO", bdMake(VmBigInt::fromI64(0), 0));
  setStatRef(rt.clsBigDecimal, "ONE", bdMake(VmBigInt::fromI64(1), 0));
  setStatRef(rt.clsBigDecimal, "TEN", bdMake(VmBigInt::fromI64(10), 0));
  auto mkEnumStat = [&](JClass* ec, const char* nm, int32_t ord) {
    JHeader* e = jvmNewObjRaw(ec);
    jvmEnumInit(e, jvmNewString(nm, strlen(nm)), ord);
    setStatRef(ec, nm, e);
  };
  {
    const char* rms[] = {"UP", "DOWN", "CEILING", "FLOOR", "HALF_UP", "HALF_DOWN", "HALF_EVEN", "UNNECESSARY"};
    for (int32_t i = 0; i < (int32_t)countof(rms); i++)
      mkEnumStat(rt.clsRoundingMode, rms[i], i);
  }
  {
    const char* tus[] = {"NANOSECONDS", "MICROSECONDS", "MILLISECONDS", "SECONDS", "MINUTES", "HOURS", "DAYS"};
    for (int32_t i = 0; i < (int32_t)countof(tus); i++)
      mkEnumStat(rt.clsTimeUnit, tus[i], i);
  }
  {
    const char* dws[] = {"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"};
    for (int32_t i = 0; i < (int32_t)countof(dws); i++)
      mkEnumStat(rt.clsDayOfWeek, dws[i], i);
  }
  auto mkCharset = [&](const char* nm) {
    JHeader* cs = jvmNewObjRaw(rt.clsCharset);
    JHeader* s = jvmNewString(nm, strlen(nm));
    memcpy(cs + 1, &s, sizeof(s));
    return cs;
  };
  setStatRef(rt.clsStandardCharsets, "UTF_8", mkCharset("UTF-8"));
  setStatRef(rt.clsStandardCharsets, "US_ASCII", mkCharset("US-ASCII"));
  setStatRef(rt.clsStandardCharsets, "ISO_8859_1", mkCharset("ISO-8859-1"));
  {
    JHeader* be = jvmNewObjRaw(rt.clsByteOrder);
    JHeader* sbe = jvmNewString("BIG_ENDIAN", 10);
    memcpy(be + 1, &sbe, 8);
    *((uint8_t*)(be + 1) + 8) = 1;
    setStatRef(rt.clsByteOrder, "BIG_ENDIAN", be);
    JHeader* le = jvmNewObjRaw(rt.clsByteOrder);
    JHeader* sle = jvmNewString("LITTLE_ENDIAN", 13);
    memcpy(le + 1, &sle, 8);
    *((uint8_t*)(le + 1) + 8) = 0;
    setStatRef(rt.clsByteOrder, "LITTLE_ENDIAN", le);
  }
  setStatRef(rt.clsInstant, "EPOCH", makeInstant(0, 0));
  setStatRef(rt.clsDuration, "ZERO", makeDuration(0, 0));
  setStatRef(rt.clsPeriod, "ZERO", makePeriod(0, 0, 0));
  auto mkDtf = [&](int32_t kind) {
    JHeader* d = jvmNewObjRaw(rt.clsDateTimeFormatter);
    ((JDtfFields*)(d + 1))->kind = kind;
    return d;
  };
  setStatRef(rt.clsDateTimeFormatter, "ISO_LOCAL_DATE", mkDtf(1));
  setStatRef(rt.clsDateTimeFormatter, "ISO_LOCAL_TIME", mkDtf(2));
  setStatRef(rt.clsDateTimeFormatter, "ISO_LOCAL_DATE_TIME", mkDtf(3));
}

static int runClassTarget(const std::string& target, const std::vector<std::string>& classPaths,
                          const char* methodName, const std::vector<std::string>& cliArgs,
                          bool useJit, bool verifyIr, bool dumpIr) {
  JvmRuntime rt;
  initRuntimeStreams(rt);
  for (const std::string& cp : classPaths)
    rt.addClassPath(cp);

  JClass* cls = nullptr;
  if (target.size() > 6 && target.substr(target.size() - 6) == ".class") {
    size_t slash = target.find_last_of('/');
    rt.addClassPath(slash == std::string::npos ? "." : target.substr(0, slash));
    cls = rt.loadFile(target.c_str());
  } else {
    if (rt.classPaths.empty())
      rt.addClassPath(".");
    std::string norm = target;
    for (char& ch : norm)
      if (ch == '.')
        ch = '/';
    cls = rt.resolveClass(norm);
  }
  if (!cls)
    return fprintf(stderr, "jvm: failed to load %s\n", target.c_str()), 1;

  rt.loadTransitive();

  JMethod* m = nullptr;
  bool isMainEntry = false;
  if (methodName)
    m = rt.findMethod(cls, methodName, "");
  else {
    m = rt.findMethod(cls, "main", "([Ljava/lang/String;)V");
    if (m)
      isMainEntry = true;
    else if (!cliArgs.empty())
      m = rt.findMethod(cls, cliArgs[0], "");
  }
  if (!m) {
    for (auto& cand : cls->methods)
      if (cand.isStatic && !cand.code.empty() && cand.name != "<clinit>") {
        m = &cand;
        break;
      }
  }
  if (!m)
    return fprintf(stderr, "jvm: method not found in %s\n", target.c_str()), 1;

  JvmJit jit;
  if (useJit && !jit.compile(rt, verifyIr, dumpIr))
    return 1;

  jvmEnsureClinit(rt, cls);

  std::vector<JVal> args;
  if (isMainEntry) {
    JClass* strArrCls = rt.resolveArrayClass("[Ljava/lang/String;");
    JHeader* arr = (JHeader*)jvmNewRefArray(strArrCls, (int32_t)cliArgs.size());
    JHeader** elems = (JHeader**)(arr + 1);
    for (size_t i = 0; i < cliArgs.size(); i++)
      elems[i] = jvmNewString(cliArgs[i].data(), cliArgs[i].size());
    args.push_back(JVal::ofRef(arr));
  } else {
    size_t argOff = (!methodName && !cliArgs.empty() && m->name == cliArgs[0]) ? 1 : 0;
    for (size_t i = 0; i < m->params.size(); i++) {
      int32_t v = (argOff + i) < cliArgs.size() ? (int32_t)strtol(cliArgs[argOff + i].c_str(), nullptr, 0) : 0;
      JType t = m->params[i];
      args.push_back(t == JT_INT ? JVal::ofInt(v) : t == JT_LONG ? JVal::ofLong(v)
                                                : t == JT_FLOAT  ? JVal::ofFloat((float)v)
                                                : t == JT_DOUBLE ? JVal::ofDouble((double)v)
                                                                 : JVal::ofRef(nullptr));
    }
  }

  JVal r = invokeMethod(rt, *cls, *m, args);
  if (!isMainEntry) {
    if (m->ret == JT_INT)
      printf("%d\n", r.i());
    else if (m->ret == JT_LONG)
      printf("%lld\n", (long long)r.l());
    else if (m->ret == JT_FLOAT)
      printf("%s\n", javaFloatToString(r.f()).c_str());
    else if (m->ret == JT_DOUBLE)
      printf("%s\n", javaDoubleToString(r.d()).c_str());
  }
  gThreadStates.clear();
  gHeap.freeAll();
  return 0;
}

static int runJarTarget(const std::string& jarPath, const std::vector<std::string>& extraClassPaths,
                        const std::vector<std::string>& cliArgs, bool useJit, bool verifyIr, bool dumpIr) {
  JarArchive jar;
  if (!jar.load(jarPath))
    return fprintf(stderr, "jvm: failed to open jar %s\n", jarPath.c_str()), 1;
  std::vector<uint8_t> mf;
  if (!jar.readEntry("META-INF/MANIFEST.MF", mf))
    return fprintf(stderr, "jvm: no META-INF/MANIFEST.MF in %s\n", jarPath.c_str()), 1;
  std::string mainCls = parseManifestAttr(mf, "Main-Class");
  if (mainCls.empty())
    return fprintf(stderr, "jvm: no Main-Class attribute in %s\n", jarPath.c_str()), 1;
  std::vector<std::string> cps;
  cps.push_back(jarPath);
  std::string mfCp = parseManifestAttr(mf, "Class-Path");
  if (!mfCp.empty()) {
    size_t sl = jarPath.find_last_of('/');
    std::string dir = sl == std::string::npos ? "" : jarPath.substr(0, sl + 1);
    size_t p = 0;
    while (p < mfCp.size()) {
      while (p < mfCp.size() && mfCp[p] == ' ')
        p++;
      size_t st = p;
      while (p < mfCp.size() && mfCp[p] != ' ')
        p++;
      if (p > st) {
        std::string item = mfCp.substr(st, p - st);
        cps.push_back((!item.empty() && item[0] == '/') ? item : (dir + item));
      }
    }
  }
  for (const std::string& cp : extraClassPaths)
    cps.push_back(cp);
  return runClassTarget(mainCls, cps, nullptr, cliArgs, useJit, verifyIr, dumpIr);
}

#include "jvm_tests.h"

}  // namespace

int main(int argc, char** argv) {
  volatile int stackAnchor = 0;
  gStackBottom = (uintptr_t)&stackAnchor;

  bool useJit = true, bench = false, selfTest = false, verifyIr = false, dumpIr = false;
  std::vector<std::string> classPaths;
  std::string target, jarTarget;
  const char* methodName = nullptr;
  std::vector<std::string> cliArgs;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (target.empty() && jarTarget.empty()) {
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
      else if ((a == "-cp" || a == "-classpath") && i + 1 < argc)
        classPaths.push_back(argv[++i]);
      else if (a == "-jar" && i + 1 < argc)
        jarTarget = argv[++i];
      else if (a == "--method" && i + 1 < argc)
        methodName = argv[++i];
      else
        target = a;
    } else
      cliArgs.push_back(a);
  }
  if (!jarTarget.empty())
    return runJarTarget(jarTarget, classPaths, cliArgs, useJit, verifyIr, dumpIr);
  if (target.empty() || selfTest)
    return runSelfTest(bench, verifyIr || !bench, dumpIr);
  return runClassTarget(target, classPaths, methodName, cliArgs, useJit, verifyIr, dumpIr);
}
