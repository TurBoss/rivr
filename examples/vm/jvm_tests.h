// rivr - embedded self-tests and .class builder for the example JVM
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#pragma once

// --- Compact standard .class binary builder for built-in self-tests ---

struct ByteBuf {
  std::vector<uint8_t> b;
  __attribute__((noinline)) void u1(uint8_t v) { b.push_back(v); }
  __attribute__((noinline)) void u2(uint16_t v) {
    b.push_back((uint8_t)(v >> 8));
    b.push_back((uint8_t)v);
  }
  __attribute__((noinline)) void u4(uint32_t v) {
    u2((uint16_t)(v >> 16));
    u2((uint16_t)v);
  }
  void u8(uint64_t v) {
    u4((uint32_t)(v >> 32));
    u4((uint32_t)v);
  }
  __attribute__((noinline)) void put(std::initializer_list<uint8_t> xs) { b.insert(b.end(), xs); }
  __attribute__((noinline)) void op2(uint8_t op, uint16_t idx) {
    b.push_back(op);
    b.push_back((uint8_t)(idx >> 8));
    b.push_back((uint8_t)idx);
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
    uint16_t fl, n, d, constVal = 0;
  };
  struct RawEx {
    uint16_t startPc, endPc, handlerPc, catchType;
  };
  struct RawM {
    uint16_t fl, n, d, ms, ml;
    std::vector<uint8_t> code;
    std::vector<RawEx> ex;
    std::vector<JLineNum> lines;
  };
  struct RawBm {
    uint16_t mh;
    std::vector<uint16_t> args;
  };
  std::vector<RawCp> cp;
  uint16_t accessFlags = 0x0021;
  uint16_t thisCls, superCls, codeName, constValName = 0, bsmName = 0, srcFileAttr = 0, srcFileIdx = 0, lntAttr = 0;
  std::vector<uint16_t> ifaces;
  std::vector<RawF> fields;
  std::vector<RawM> methods;
  std::vector<RawBm> bsms;

  ClassWriter(std::string_view nm, std::string_view sup = "java/lang/Object", uint16_t fl = 0x0021)
      : accessFlags(fl) {
    thisCls = addClass(nm);
    superCls = addClass(sup);
    codeName = addUtf8("Code");
  }
  __attribute__((noinline)) uint16_t addUtf8(std::string_view s) {
    for (size_t i = 0; i < cp.size(); i++)
      if (cp[i].tag == CP_Utf8 && cp[i].s == s)
        return (uint16_t)(i + 1);
    cp.push_back({CP_Utf8, 0, 0, 0, std::string(s)});
    return (uint16_t)cp.size();
  }
  __attribute__((noinline)) uint16_t addClass(std::string_view s) {
    uint16_t u = addUtf8(s);
    cp.push_back({CP_Class, u, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  __attribute__((noinline)) uint16_t addString(std::string_view s) {
    uint16_t u = addUtf8(s);
    cp.push_back({CP_String, u, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addInt(int32_t v) {
    cp.push_back({CP_Integer, 0, 0, (uint32_t)v, ""});
    return (uint16_t)cp.size();
  }
  __attribute__((noinline)) uint16_t addMember(uint8_t tg, std::string_view c, std::string_view n, std::string_view d) {
    uint16_t ci = addClass(c), nu = addUtf8(n), du = addUtf8(d);
    cp.push_back({CP_NameAndType, nu, du, 0, ""});
    uint16_t nt = (uint16_t)cp.size();
    cp.push_back({tg, ci, nt, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addMethodHandle(uint8_t kind, uint16_t refIdx) {
    cp.push_back({CP_MethodHandle, kind, refIdx, 0, ""});
    return (uint16_t)cp.size();
  }
  __attribute__((noinline)) uint16_t addMethodType(std::string_view desc) {
    uint16_t du = addUtf8(desc);
    cp.push_back({CP_MethodType, du, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  __attribute__((noinline)) uint16_t addInvokeDynamic(uint16_t bsmIdx, std::string_view nm, std::string_view desc) {
    uint16_t nu = addUtf8(nm), du = addUtf8(desc);
    cp.push_back({CP_NameAndType, nu, du, 0, ""});
    uint16_t nt = (uint16_t)cp.size();
    cp.push_back({CP_InvokeDynamic, bsmIdx, nt, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addBootstrapMethod(uint16_t mh, std::vector<uint16_t> args) {
    if (!bsmName)
      bsmName = addUtf8("BootstrapMethods");
    uint16_t idx = (uint16_t)bsms.size();
    bsms.push_back({mh, std::move(args)});
    return idx;
  }
  uint16_t addDouble(double d) {
    cp.push_back({CP_Double, 0, 0, vmF64Bits(d), ""});
    uint16_t idx = (uint16_t)cp.size();
    cp.push_back({0, 0, 0, 0, ""});
    return idx;
  }
  void addInterface(std::string_view s) { ifaces.push_back(addClass(s)); }
  __attribute__((noinline)) void addField(uint16_t fl, std::string_view n, std::string_view d, uint16_t cv = 0) {
    if (cv && !constValName)
      constValName = addUtf8("ConstantValue");
    fields.push_back({fl, addUtf8(n), addUtf8(d), cv});
  }
  void setSourceFile(std::string_view sf) {
    srcFileAttr = addUtf8("SourceFile");
    srcFileIdx = addUtf8(sf);
  }
  __attribute__((noinline)) void addMethod(uint16_t fl, std::string_view n, std::string_view d, uint16_t ms, uint16_t ml,
                                           std::vector<uint8_t> c, std::vector<RawEx> ex = {}, std::vector<JLineNum> lines = {}) {
    if (!lines.empty() && !lntAttr)
      lntAttr = addUtf8("LineNumberTable");
    methods.push_back({fl, addUtf8(n), addUtf8(d), ms, ml, std::move(c), std::move(ex), std::move(lines)});
  }
  std::vector<uint8_t> finish() const {
    ByteBuf o;
    o.u4(0xCAFEBABEu);
    o.u2(0);
    o.u2(55);
    o.u2((uint16_t)(cp.size() + 1));
    for (const RawCp& e : cp) {
      if (!e.tag)
        continue;
      o.u1(e.tag);
      if (e.tag == CP_Utf8) {
        o.u2((uint16_t)e.s.size());
        for (char ch : e.s)
          o.u1((uint8_t)ch);
      } else if (e.tag == CP_Class || e.tag == CP_String || e.tag == CP_MethodType)
        o.u2(e.a);
      else if (e.tag == CP_Integer || e.tag == CP_Float)
        o.u4((uint32_t)e.v);
      else if (e.tag == CP_Double || e.tag == CP_Long)
        o.u8(e.v);
      else if (e.tag == CP_MethodHandle) {
        o.u1((uint8_t)e.a);
        o.u2(e.b);
      } else {
        o.u2(e.a);
        o.u2(e.b);
      }
    }
    o.u2(accessFlags);
    o.u2(thisCls);
    o.u2(superCls);
    o.u2((uint16_t)ifaces.size());
    for (uint16_t ic : ifaces)
      o.u2(ic);
    o.u2((uint16_t)fields.size());
    for (const RawF& f : fields) {
      o.u2(f.fl);
      o.u2(f.n);
      o.u2(f.d);
      if (f.constVal) {
        o.u2(1);
        o.u2(constValName);
        o.u4(2);
        o.u2(f.constVal);
      } else
        o.u2(0);
    }
    o.u2((uint16_t)methods.size());
    for (const RawM& m : methods) {
      o.u2(m.fl);
      o.u2(m.n);
      o.u2(m.d);
      if (m.code.empty()) {
        o.u2(0);
        continue;
      }
      o.u2(1);
      o.u2(codeName);
      uint32_t subLen = m.lines.empty() ? 0 : (uint32_t)(8 + m.lines.size() * 4);
      o.u4((uint32_t)(12 + m.code.size() + m.ex.size() * 8 + subLen));
      o.u2(m.ms);
      o.u2(m.ml);
      o.u4((uint32_t)m.code.size());
      for (uint8_t x : m.code)
        o.u1(x);
      o.u2((uint16_t)m.ex.size());
      for (const RawEx& eh : m.ex) {
        o.u2(eh.startPc);
        o.u2(eh.endPc);
        o.u2(eh.handlerPc);
        o.u2(eh.catchType);
      }
      if (!m.lines.empty()) {
        o.u2(1);
        o.u2(lntAttr);
        o.u4((uint32_t)(2 + m.lines.size() * 4));
        o.u2((uint16_t)m.lines.size());
        for (const JLineNum& ln : m.lines) {
          o.u2(ln.startPc);
          o.u2(ln.line);
        }
      } else
        o.u2(0);
    }
    uint16_t nClsAttr = (uint16_t)((!bsms.empty() ? 1 : 0) + (srcFileAttr ? 1 : 0));
    o.u2(nClsAttr);
    if (srcFileAttr) {
      o.u2(srcFileAttr);
      o.u4(2);
      o.u2(srcFileIdx);
    }
    if (!bsms.empty()) {
      o.u2(bsmName);
      uint32_t blen = 2;
      for (const RawBm& bm : bsms)
        blen += 4 + (uint32_t)bm.args.size() * 2;
      o.u4(blen);
      o.u2((uint16_t)bsms.size());
      for (const RawBm& bm : bsms) {
        o.u2(bm.mh);
        o.u2((uint16_t)bm.args.size());
        for (uint16_t a : bm.args)
          o.u2(a);
      }
    }
    return o.b;
  }
};

// --- Built-in Self-Test Classes ---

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

// Abstract Shape base + 3 subclasses (Circle, Square, Tri) for inheritance, vtable, PIC devirt, instanceof, checkcast.
static std::vector<uint8_t> buildShapeBase() {
  ClassWriter w("Shape", "java/lang/Object", 0x0421);
  w.addField(0x0001, "scale", "I");
  uint16_t fScale = w.addMember(CP_Fieldref, "Shape", "scale", "I");
  uint16_t oi = w.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
  {
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb7, oi);
    c.put({0x2a, 0x1b});
    c.op2(0xb5, fScale);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(I)V", 2, 2, std::move(c.b));
  }
  w.addMethod(0x0401, "eval", "(I)I", 0, 0, {});
  return w.finish();
}

static std::vector<uint8_t> buildShapeSub(const std::string& nm, int32_t mul, int32_t add) {
  ClassWriter w(nm, "Shape");
  uint16_t supInit = w.addMember(CP_Methodref, "Shape", "<init>", "(I)V");
  uint16_t fScale = w.addMember(CP_Fieldref, nm, "scale", "I");
  {
    ByteBuf c;
    c.put({0x2a, 0x1b});
    c.op2(0xb7, supInit);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(I)V", 2, 2, std::move(c.b));
  }
  {  // eval(int x) { return this.scale * mul + x + add; }
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb4, fScale);
    c.put({0x10, (uint8_t)mul, 0x68, 0x1b, 0x60, 0x10, (uint8_t)add, 0x60, 0xac});
    w.addMethod(0x0001, "eval", "(I)I", 3, 2, std::move(c.b));
  }
  return w.finish();
}

// TreeNode class for GC stress test (BinaryTrees)
static std::vector<uint8_t> buildTreeNodeClass() {
  ClassWriter w("TreeNode");
  w.addField(0x0001, "left", "LTreeNode;");
  w.addField(0x0001, "right", "LTreeNode;");
  w.addField(0x0001, "item", "I");
  uint16_t fL = w.addMember(CP_Fieldref, "TreeNode", "left", "LTreeNode;");
  uint16_t fR = w.addMember(CP_Fieldref, "TreeNode", "right", "LTreeNode;");
  uint16_t fI = w.addMember(CP_Fieldref, "TreeNode", "item", "I");
  uint16_t oi = w.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
  uint16_t tnCls = w.addClass("TreeNode");
  uint16_t tnInit = w.addMember(CP_Methodref, "TreeNode", "<init>", "(LTreeNode;LTreeNode;I)V");
  uint16_t mkRef = w.addMember(CP_Methodref, "TreeNode", "make", "(II)LTreeNode;");
  uint16_t chkRef = w.addMember(CP_Methodref, "TreeNode", "check", "()I");
  {
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb7, oi);
    c.put({0x2a, 0x2b});
    c.op2(0xb5, fL);
    c.put({0x2a, 0x2c});
    c.op2(0xb5, fR);
    c.put({0x2a, 0x1d});
    c.op2(0xb5, fI);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(LTreeNode;LTreeNode;I)V", 2, 4, std::move(c.b));
  }
  {  // static TreeNode make(int item, int depth)
    ByteBuf c;
    c.u1(0x1b);
    size_t brLeaf = c.br(0x9e);  // ifle leaf
    c.op2(0xbb, tnCls);
    c.u1(0x59);
    c.put({0x1a, 0x05, 0x68, 0x04, 0x64, 0x1b, 0x04, 0x64});
    c.op2(0xb8, mkRef);
    c.put({0x1a, 0x05, 0x68, 0x1b, 0x04, 0x64});
    c.op2(0xb8, mkRef);
    c.u1(0x1a);
    c.op2(0xb7, tnInit);
    c.u1(0xb0);
    c.patchBr(brLeaf, c.b.size());
    c.op2(0xbb, tnCls);
    c.put({0x59, 0x01, 0x01, 0x1a});
    c.op2(0xb7, tnInit);
    c.u1(0xb0);
    w.addMethod(0x0009, "make", "(II)LTreeNode;", 6, 2, std::move(c.b));
  }
  {  // int check()
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb4, fL);
    size_t brNull = c.br(0xc6);
    c.u1(0x2a);
    c.op2(0xb4, fI);
    c.u1(0x2a);
    c.op2(0xb4, fL);
    c.op2(0xb6, chkRef);
    c.u1(0x60);
    c.u1(0x2a);
    c.op2(0xb4, fR);
    c.op2(0xb6, chkRef);
    c.put({0x64, 0xac});
    c.patchBr(brNull, c.b.size());
    c.u1(0x2a);
    c.op2(0xb4, fI);
    c.u1(0xac);
    w.addMethod(0x0001, "check", "()I", 3, 1, std::move(c.b));
  }
  return w.finish();
}

// Enum class Color { RED, GREEN, BLUE } for testing java/lang/Enum & array.clone()
static std::vector<uint8_t> buildColorEnumClass() {
  ClassWriter w("Color", "java/lang/Enum");
  w.addField(0x4019, "RED", "LColor;");
  w.addField(0x4019, "GREEN", "LColor;");
  w.addField(0x4019, "BLUE", "LColor;");
  w.addField(0x101a, "$VALUES", "[LColor;");
  uint16_t cCls = w.addClass("Color");
  uint16_t cInit = w.addMember(CP_Methodref, "Color", "<init>", "(Ljava/lang/String;I)V");
  uint16_t eInit = w.addMember(CP_Methodref, "java/lang/Enum", "<init>", "(Ljava/lang/String;I)V");
  uint16_t fRed = w.addMember(CP_Fieldref, "Color", "RED", "LColor;");
  uint16_t fGrn = w.addMember(CP_Fieldref, "Color", "GREEN", "LColor;");
  uint16_t fBlu = w.addMember(CP_Fieldref, "Color", "BLUE", "LColor;");
  uint16_t fVals = w.addMember(CP_Fieldref, "Color", "$VALUES", "[LColor;");
  uint16_t arrClone = w.addMember(CP_Methodref, "[LColor;", "clone", "()Ljava/lang/Object;");
  uint16_t arrCls = w.addClass("[LColor;");
  uint16_t sRed = w.addString("RED"), sGrn = w.addString("GREEN"), sBlu = w.addString("BLUE");
  {
    ByteBuf c;
    c.put({0x2a, 0x2b, 0x1c});
    c.op2(0xb7, eInit);
    c.u1(0xb1);
    w.addMethod(0x0002, "<init>", "(Ljava/lang/String;I)V", 3, 3, std::move(c.b));
  }
  {
    ByteBuf c;
    c.op2(0xbb, cCls);
    c.u1(0x59);
    c.op2(0x13, sRed);
    c.u1(0x03);
    c.op2(0xb7, cInit);
    c.op2(0xb3, fRed);
    c.op2(0xbb, cCls);
    c.u1(0x59);
    c.op2(0x13, sGrn);
    c.u1(0x04);
    c.op2(0xb7, cInit);
    c.op2(0xb3, fGrn);
    c.op2(0xbb, cCls);
    c.u1(0x59);
    c.op2(0x13, sBlu);
    c.u1(0x05);
    c.op2(0xb7, cInit);
    c.op2(0xb3, fBlu);
    c.u1(0x06);
    c.op2(0xbd, cCls);
    c.put({0x59, 0x03});
    c.op2(0xb2, fRed);
    c.put({0x53, 0x59, 0x04});
    c.op2(0xb2, fGrn);
    c.put({0x53, 0x59, 0x05});
    c.op2(0xb2, fBlu);
    c.u1(0x53);
    c.op2(0xb3, fVals);
    c.u1(0xb1);
    w.addMethod(0x0008, "<clinit>", "()V", 5, 0, std::move(c.b));
  }
  {
    ByteBuf c;
    c.op2(0xb2, fVals);
    c.op2(0xb6, arrClone);
    c.op2(0xc0, arrCls);
    c.u1(0xb0);
    w.addMethod(0x0009, "values", "()[LColor;", 2, 0, std::move(c.b));
  }
  return w.finish();
}

static std::vector<uint8_t> buildBenchClass() {
  ClassWriter w("Bench");
  uint16_t cv42 = w.addInt(42);
  w.addField(0x0019, "CONST_VAL", "I", cv42);
  w.addField(0x0009, "INIT_VAL", "I");
  uint16_t fConst = w.addMember(CP_Fieldref, "Bench", "CONST_VAL", "I");
  uint16_t fInit = w.addMember(CP_Fieldref, "Bench", "INIT_VAL", "I");

  uint16_t fibRef = w.addMember(CP_Methodref, "Bench", "fib", "(I)I");
  uint16_t ptCls = w.addClass("Point");
  uint16_t ptInit = w.addMember(CP_Methodref, "Point", "<init>", "(II)V");
  uint16_t ptStep = w.addMember(CP_Methodref, "Point", "step", "(I)V");
  uint16_t ptX = w.addMember(CP_Fieldref, "Point", "x", "I"), ptY = w.addMember(CP_Fieldref, "Point", "y", "I");
  uint16_t halfConst = w.addDouble(0.5);

  uint16_t shapeCls = w.addClass("Shape");
  uint16_t shA = w.addClass("ShapeA"), shB = w.addClass("ShapeB"), shC = w.addClass("ShapeC");
  uint16_t shAInit = w.addMember(CP_Methodref, "ShapeA", "<init>", "(I)V");
  uint16_t shBInit = w.addMember(CP_Methodref, "ShapeB", "<init>", "(I)V");
  uint16_t shCInit = w.addMember(CP_Methodref, "ShapeC", "<init>", "(I)V");
  uint16_t shEval = w.addMember(CP_Methodref, "Shape", "eval", "(I)I");

  uint16_t sbCls = w.addClass("java/lang/StringBuilder");
  uint16_t sbInit = w.addMember(CP_Methodref, "java/lang/StringBuilder", "<init>", "()V");
  uint16_t sbAppS = w.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(Ljava/lang/String;)Ljava/lang/StringBuilder;");
  uint16_t sbAppI = w.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(I)Ljava/lang/StringBuilder;");
  uint16_t sbToStr = w.addMember(CP_Methodref, "java/lang/StringBuilder", "toString", "()Ljava/lang/String;");
  uint16_t strLen = w.addMember(CP_Methodref, "java/lang/String", "length", "()I");
  uint16_t strEq = w.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
  uint16_t strHello = w.addString("val=");
  uint16_t strExpect = w.addString("val=123");
  uint16_t strNum = w.addString("456");
  uint16_t parseIntRef = w.addMember(CP_Methodref, "java/lang/Integer", "parseInt", "(Ljava/lang/String;)I");
  uint16_t sqrtRef = w.addMember(CP_Methodref, "java/lang/Math", "sqrt", "(D)D");
  uint16_t floorRef = w.addMember(CP_Methodref, "java/lang/Math", "floor", "(D)D");
  uint16_t ceilRef = w.addMember(CP_Methodref, "java/lang/Math", "ceil", "(D)D");
  uint16_t absIRef = w.addMember(CP_Methodref, "java/lang/Math", "abs", "(I)I");
  uint16_t minIRef = w.addMember(CP_Methodref, "java/lang/Math", "min", "(II)I");
  uint16_t maxIRef = w.addMember(CP_Methodref, "java/lang/Math", "max", "(II)I");
  uint16_t maxDRef = w.addMember(CP_Methodref, "java/lang/Math", "max", "(DD)D");
  uint16_t matCls = w.addClass("[[I");
  uint16_t fillBRef = w.addMember(CP_Methodref, "java/util/Arrays", "fill", "([ZZ)V");
  uint16_t tnMake = w.addMember(CP_Methodref, "TreeNode", "make", "(II)LTreeNode;");
  uint16_t tnCheck = w.addMember(CP_Methodref, "TreeNode", "check", "()I");
  uint16_t reCls = w.addClass("java/lang/RuntimeException");
  uint16_t aeCls = w.addClass("java/lang/ArithmeticException");
  uint16_t reInit = w.addMember(CP_Methodref, "java/lang/RuntimeException", "<init>", "(Ljava/lang/String;)V");
  uint16_t strBoom = w.addString("boom");
  uint16_t divHelperRef = w.addMember(CP_Methodref, "Bench", "divHelper", "(II)I");

  // Bootstrap method for invokedynamic StringConcatFactory.makeConcatWithConstants
  uint16_t scfRef = w.addMember(CP_Methodref, "java/lang/invoke/StringConcatFactory", "makeConcatWithConstants",
                                "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/invoke/CallSite;");
  uint16_t scfMh = w.addMethodHandle(6, scfRef);
  uint16_t recipeStr = w.addString("x=\x01,y=\x01");
  uint16_t bsmIdx = w.addBootstrapMethod(scfMh, {recipeStr});
  uint16_t indyConcat = w.addInvokeDynamic(bsmIdx, "makeConcatWithConstants", "(ILjava/lang/String;)Ljava/lang/String;");
  uint16_t strOk = w.addString("ok");
  uint16_t strIndyExpect = w.addString("x=7,y=ok");

  {  // <clinit>: INIT_VAL = CONST_VAL + 58 (= 100)
    ByteBuf c;
    c.op2(0xb2, fConst);
    c.put({0x10, 58, 0x60});
    c.op2(0xb3, fInit);
    c.u1(0xb1);
    w.addMethod(0x0008, "<clinit>", "()V", 2, 0, std::move(c.b));
  }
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
  {  // (d) walk(int n)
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
  {  // (f) polyTest(int n): Shape[] anewarray + 3 subclasses invokevirtual PIC + instanceof + checkcast
    ByteBuf c;
    c.u1(0x06);
    c.op2(0xbd, shapeCls);
    c.u1(0x4c);  // loc1 = new Shape[3]
    c.put({0x2b, 0x03});
    c.op2(0xbb, shA);
    c.put({0x59, 0x05});
    c.op2(0xb7, shAInit);
    c.u1(0x53);  // arr[0] = new ShapeA(2)
    c.put({0x2b, 0x04});
    c.op2(0xbb, shB);
    c.put({0x59, 0x06});
    c.op2(0xb7, shBInit);
    c.u1(0x53);  // arr[1] = new ShapeB(3)
    c.put({0x2b, 0x05});
    c.op2(0xbb, shC);
    c.put({0x59, 0x07});
    c.op2(0xb7, shCInit);
    c.u1(0x53);  // arr[2] = new ShapeC(4)
    // Verify instanceof & checkcast: (arr[0] instanceof ShapeA) + (arr[1] instanceof ShapeA) + ((ShapeB)arr[1]).eval(1)
    c.put({0x2b, 0x03, 0x32});
    c.op2(0xc1, shA);  // 1
    c.put({0x2b, 0x04, 0x32});
    c.op2(0xc1, shA);  // 0
    c.u1(0x60);
    c.put({0x2b, 0x04, 0x32});
    c.op2(0xc0, shB);
    c.u1(0x04);
    c.op2(0xb6, shEval);
    c.put({0x60, 0x3d});  // loc2 = sum
    c.put({0x03, 0x3e});  // loc3 = i = 0
    size_t lp = c.b.size();
    c.put({0x1d, 0x1a});
    size_t br = c.br(0xa2);
    c.put({0x1c, 0x2b, 0x1d, 0x06, 0x70, 0x32, 0x1d});
    c.op2(0xb6, shEval);
    c.put({0x60, 0x3d, 0x84, 3, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.put({0x1c, 0xac});
    w.addMethod(0x0009, "polyTest", "(I)I", 6, 4, std::move(c.b));
  }
  {  // (g) featureTest(): clinit + StringBuilder + invokedynamic + Math + Arrays.fill + Integer.parseInt
    ByteBuf c;
    c.op2(0xb2, fInit);  // 100
    // StringBuilder: "val=" + 123 equals "val=123" -> +1, length -> +7
    c.op2(0xbb, sbCls);
    c.u1(0x59);
    c.op2(0xb7, sbInit);
    c.op2(0x13, strHello);
    c.op2(0xb6, sbAppS);
    c.put({0x10, 123});
    c.op2(0xb6, sbAppI);
    c.op2(0xb6, sbToStr);
    c.u1(0x59);
    c.op2(0x13, strExpect);
    c.op2(0xb6, strEq);
    c.put({0x5f});
    c.op2(0xb6, strLen);
    c.put({0x60, 0x60});  // + 8
    // invokedynamic: "x=" + 7 + ",y=" + "ok" equals "x=7,y=ok" -> +1
    c.put({0x10, 7});
    c.op2(0x13, strOk);
    c.op2(0xba, indyConcat);
    c.u1(0);
    c.u1(0);
    c.op2(0x13, strIndyExpect);
    c.op2(0xb6, strEq);
    c.u1(0x60);  // + 1
    // Integer.parseInt("456") -> +456
    c.op2(0x13, strNum);
    c.op2(0xb8, parseIntRef);
    c.u1(0x60);
    // Math: (int)(floor(sqrt(81.0)) + ceil(2.1) + max(3.5, 5.5)) + abs(-11) = 9 + 3 + 5 + 11 = 28
    c.put({0x10, 81, 0x87});
    c.op2(0xb8, sqrtRef);
    c.op2(0xb8, floorRef);
    c.u1(0x8e);
    c.u1(0x60);
    c.op2(0x14, w.addDouble(2.1));
    c.op2(0xb8, ceilRef);
    c.u1(0x8e);
    c.u1(0x60);
    c.op2(0x14, w.addDouble(3.5));
    c.op2(0x14, w.addDouble(5.5));
    c.op2(0xb8, maxDRef);
    c.u1(0x8e);
    c.u1(0x60);
    c.put({0x10, (uint8_t)-11});
    c.op2(0xb8, absIRef);
    c.u1(0x60);
    // Arrays.fill(boolean[10], true) -> arr[9] == 1 -> +1
    c.put({0x10, 10, 0xbc, 4, 0x59, 0x04});
    c.op2(0xb8, fillBRef);
    c.put({0x10, 9, 0x33, 0x60});
    // Math.min(8, 3) + Math.max(4, 9) = 3 + 9 = 12
    c.put({0x10, 8, 0x06});
    c.op2(0xb8, minIRef);
    c.u1(0x60);
    c.put({0x07, 0x10, 9});
    c.op2(0xb8, maxIRef);
    c.u1(0x60);
    // multianewarray int[2][3]: m[1][2] = 5 -> +5
    c.put({0x05, 0x06, 0xc5});
    c.u2(matCls);
    c.put({2, 0x59, 0x04, 0x32, 0x05, 0x08, 0x4f, 0x04, 0x32, 0x05, 0x2e, 0x60, 0xac});
    w.addMethod(0x0009, "featureTest", "()I", 8, 1, std::move(c.b));
  }
  {  // (h) divHelper(int a, int b) -> JITted callee that throws ArithmeticException on b==0
    ByteBuf c;
    c.put({0x1a, 0x1b, 0x6c, 0xac});
    w.addMethod(0x0009, "divHelper", "(II)I", 2, 2, std::move(c.b));
  }
  {  // (i) tryCatchTest(): catches ArithmeticException thrown from JITted divHelper + explicit athrow RuntimeException
    ByteBuf c;
    c.put({0x03, 0x3b});  // loc0 = acc = 0
    // try { divHelper(10, 0); } catch (ArithmeticException e) { acc += 17; }
    uint16_t t1Start = (uint16_t)c.b.size();
    c.put({0x10, 10, 0x03});
    c.op2(0xb8, divHelperRef);
    c.u1(0x57);
    uint16_t t1End = (uint16_t)c.b.size();
    size_t skip1 = c.br(0xa7);
    uint16_t h1Pc = (uint16_t)c.b.size();
    c.put({0x57, 0x84, 0, 17});
    c.patchBr(skip1, c.b.size());
    // try { throw new RuntimeException("boom"); } catch (RuntimeException e) { acc += 25; }
    uint16_t t2Start = (uint16_t)c.b.size();
    c.op2(0xbb, reCls);
    c.u1(0x59);
    c.op2(0x13, strBoom);
    c.op2(0xb7, reInit);
    c.u1(0xbf);
    uint16_t t2End = (uint16_t)c.b.size();
    uint16_t h2Pc = (uint16_t)c.b.size();
    c.put({0x57, 0x84, 0, 25, 0x1a, 0xac});
    w.addMethod(0x0009, "tryCatchTest", "()I", 4, 1, std::move(c.b),
                {{t1Start, t1End, h1Pc, aeCls}, {t2Start, t2End, h2Pc, reCls}});
  }
  {  // (j) gcStress(int iters): allocates many depth-10 TreeNodes across GC cycles and returns sum of checks
    ByteBuf c;
    c.put({0x03, 0x3c, 0x03, 0x3d});  // loc1=sum=0, loc2=i=0
    size_t lp = c.b.size();
    c.put({0x1c, 0x1a});
    size_t br = c.br(0xa2);
    c.put({0x1b, 0x1c, 0x10, 10});
    c.op2(0xb8, tnMake);
    c.op2(0xb6, tnCheck);
    c.put({0x60, 0x3c, 0x84, 2, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.put({0x1b, 0xac});
    w.addMethod(0x0009, "gcStress", "(I)I", 4, 3, std::move(c.b));
  }
  {  // (k) lambdaBody(int cap, int x) { return cap * x + 1; }
    ByteBuf c;
    c.put({0x1a, 0x1b, 0x68, 0x04, 0x60, 0xac});
    w.addMethod(0x000a, "lambdaBody", "(II)I", 2, 2, std::move(c.b));
  }
  {  // (l) round2Test(): LambdaMetafactory + ArrayList + Iterator + HashMap + HashSet + Arrays.sort + Enum + String + Random
    uint16_t lmfRef = w.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                  "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/CallSite;");
    uint16_t lmfMh = w.addMethodHandle(6, lmfRef);
    uint16_t lamTargetRef = w.addMember(CP_Methodref, "Bench", "lambdaBody", "(II)I");
    uint16_t lamTargetMh = w.addMethodHandle(6, lamTargetRef);
    uint16_t samMt = w.addMethodType("(I)I");
    uint16_t lmfBsm = w.addBootstrapMethod(lmfMh, {samMt, lamTargetMh, samMt});
    uint16_t indyLam = w.addInvokeDynamic(lmfBsm, "applyAsInt", "(I)Ljava/util/function/IntUnaryOperator;");
    uint16_t applyRef = w.addMember(CP_InterfaceMethodref, "java/util/function/IntUnaryOperator", "applyAsInt", "(I)I");

    uint16_t alCls = w.addClass("java/util/ArrayList");
    uint16_t alInit = w.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t alAdd = w.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t alItr = w.addMember(CP_Methodref, "java/util/ArrayList", "iterator", "()Ljava/util/Iterator;");
    uint16_t itrHas = w.addMember(CP_InterfaceMethodref, "java/util/Iterator", "hasNext", "()Z");
    uint16_t itrNext = w.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t intCls = w.addClass("java/lang/Integer");
    uint16_t intBox = w.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t intUnbox = w.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");

    uint16_t hmCls = w.addClass("java/util/HashMap");
    uint16_t hmInit = w.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t hmPut = w.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t hmGet = w.addMember(CP_Methodref, "java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t hsCls = w.addClass("java/util/HashSet");
    uint16_t hsInit = w.addMember(CP_Methodref, "java/util/HashSet", "<init>", "()V");
    uint16_t hsAdd = w.addMember(CP_Methodref, "java/util/HashSet", "add", "(Ljava/lang/Object;)Z");
    uint16_t hsSize = w.addMember(CP_Methodref, "java/util/HashSet", "size", "()I");
    uint16_t sortI = w.addMember(CP_Methodref, "java/util/Arrays", "sort", "([I)V");
    uint16_t colVals = w.addMember(CP_Methodref, "Color", "values", "()[LColor;");
    uint16_t enumOrd = w.addMember(CP_Methodref, "java/lang/Enum", "ordinal", "()I");
    uint16_t sKey = w.addString("k1");
    uint16_t sDirty = w.addString("  hi,rivr  ");
    uint16_t sComma = w.addString(",");
    uint16_t sTrim = w.addMember(CP_Methodref, "java/lang/String", "trim", "()Ljava/lang/String;");
    uint16_t sSplit = w.addMember(CP_Methodref, "java/lang/String", "split", "(Ljava/lang/String;)[Ljava/lang/String;");

    ByteBuf c;
    // loc0 = acc = 0
    c.put({0x03, 0x3b});
    // 1. Capturing lambda: fn = x -> 3 * x + 1; acc += fn.applyAsInt(10) (= 31)
    c.u1(0x06);
    c.op2(0xba, indyLam);
    c.put({0, 0, 0x10, 10});
    c.op2(0xb9, applyRef);
    c.put({2, 0, 0x1a, 0x60, 0x3b});
    // 2. ArrayList + Iterator: [10, 20] -> sum = 30
    c.op2(0xbb, alCls);
    c.u1(0x59);
    c.op2(0xb7, alInit);
    c.u1(0x4c);  // loc1 = list
    c.put({0x2b, 0x10, 10});
    c.op2(0xb8, intBox);
    c.op2(0xb6, alAdd);
    c.put({0x57, 0x2b, 0x10, 20});
    c.op2(0xb8, intBox);
    c.op2(0xb6, alAdd);
    c.put({0x57, 0x2b});
    c.op2(0xb6, alItr);
    c.u1(0x4d);  // loc2 = itr
    size_t lp = c.b.size();
    c.u1(0x2c);
    c.op2(0xb9, itrHas);
    c.put({1, 0});
    size_t brEnd = c.br(0x99);
    c.put({0x1a, 0x2c});
    c.op2(0xb9, itrNext);
    c.put({1, 0});
    c.op2(0xc0, intCls);
    c.op2(0xb6, intUnbox);
    c.put({0x60, 0x3b});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(brEnd, c.b.size());
    // 3. HashMap: put("k1", 40) -> get("k1") = 40
    c.op2(0xbb, hmCls);
    c.u1(0x59);
    c.op2(0xb7, hmInit);
    c.u1(0x4e);  // loc3 = map
    c.u1(0x2d);
    c.op2(0x13, sKey);
    c.put({0x10, 40});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hmPut);
    c.put({0x57, 0x1a, 0x2d});
    c.op2(0x13, sKey);
    c.op2(0xb6, hmGet);
    c.op2(0xc0, intCls);
    c.op2(0xb6, intUnbox);
    c.put({0x60, 0x3b});
    // 4. HashSet: add(1), add(1), add(2) -> size = 2
    c.op2(0xbb, hsCls);
    c.u1(0x59);
    c.op2(0xb7, hsInit);
    c.put({0x59, 0x04});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hsAdd);
    c.put({0x57, 0x59, 0x04});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hsAdd);
    c.put({0x57, 0x59, 0x05});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hsAdd);
    c.u1(0x57);
    c.op2(0xb6, hsSize);
    c.put({0x1a, 0x60, 0x3b});
    // 5. Arrays.sort([9, 2, 5]) -> a[0] = 2
    c.put({0x06, 0xbc, 10, 0x59, 0x03, 0x10, 9, 0x4f, 0x59, 0x04, 0x05, 0x4f, 0x59, 0x05, 0x08, 0x4f, 0x59});
    c.op2(0xb8, sortI);
    c.put({0x03, 0x2e, 0x1a, 0x60, 0x3b});
    // 6. Enum Color.values()[2].ordinal() = 2
    c.op2(0xb8, colVals);
    c.put({0x05, 0x32});
    c.op2(0xb6, enumOrd);
    c.put({0x1a, 0x60, 0x3b});
    // 7. String trim + split: "  hi,rivr  ".trim().split(",")[1].length() = 4
    c.op2(0x13, sDirty);
    c.op2(0xb6, sTrim);
    c.op2(0x13, sComma);
    c.op2(0xb6, sSplit);
    c.put({0x04, 0x32});
    c.op2(0xb6, strLen);
    c.put({0x1a, 0x60, 0xac});
    // Total = 31 + 30 + 40 + 2 + 2 + 2 + 4 = 111
    w.addMethod(0x0009, "round2Test", "()I", 8, 5, std::move(c.b));
  }
  return w.finish();
}

// --- Self-Test Helpers: Minimal ZIP/DEFLATE Writer & Core Feature Tests ---

static uint32_t zipCrc32(const uint8_t* p, size_t n) {
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < n; i++) {
    crc ^= p[i];
    for (int b = 0; b < 8; b++)
      crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
  }
  return ~crc;
}

static uint32_t revBits(uint32_t v, int n) {
  uint32_t r = 0;
  for (int i = 0; i < n; i++) {
    r = (r << 1) | (v & 1u);
    v >>= 1;
  }
  return r;
}

struct BitWriter {
  std::vector<uint8_t> out;
  uint32_t buf = 0;
  int cnt = 0;
  void writeBits(uint32_t v, int n) {
    buf |= v << cnt;
    cnt += n;
    while (cnt >= 8) {
      out.push_back((uint8_t)(buf & 0xffu));
      buf >>= 8;
      cnt -= 8;
    }
  }
  void flush() {
    if (cnt > 0) {
      out.push_back((uint8_t)(buf & 0xffu));
      buf = 0;
      cnt = 0;
    }
  }
};

// RFC 1951 fixed Huffman DEFLATE encoder (literals + simple LZ77 backrefs) for self-test JARs.
static std::vector<uint8_t> deflateFixed(const uint8_t* data, size_t len) {
  BitWriter bw;
  bw.writeBits(1, 1);  // BFINAL=1
  bw.writeBits(1, 2);  // BTYPE=01 (fixed Huffman)
  auto emitLit = [&](uint32_t sym) {
    if (sym <= 143)
      bw.writeBits(revBits(0x30u + sym, 8), 8);
    else if (sym <= 255)
      bw.writeBits(revBits(0x190u + (sym - 144), 9), 9);
    else if (sym <= 279)
      bw.writeBits(revBits(sym - 256, 7), 7);
    else
      bw.writeBits(revBits(0xc0u + (sym - 280), 8), 8);
  };
  for (size_t i = 0; i < len;) {
    // Look for a short repeat match (dist 1..4, len 3..10) to exercise LZ77 backrefs too.
    size_t bestLen = 0, bestDist = 0;
    for (size_t d = 1; d <= 4 && d <= i; d++) {
      size_t ml = 0;
      while (ml < 10 && i + ml < len && data[i + ml] == data[i + ml - d])
        ml++;
      if (ml >= 3 && ml > bestLen) {
        bestLen = ml;
        bestDist = d;
      }
    }
    if (bestLen >= 3) {
      emitLit(257u + (uint32_t)(bestLen - 3));
      bw.writeBits(revBits((uint32_t)(bestDist - 1), 5), 5);
      i += bestLen;
    } else {
      emitLit(data[i++]);
    }
  }
  emitLit(256);  // EOB
  bw.flush();
  return bw.out;
}

// RFC 1951 dynamic Huffman DEFLATE encoder (BTYPE=10, 9-bit flat tree for 0..256) for self-test JARs.
static std::vector<uint8_t> deflateDynamic(const uint8_t* data, size_t len) {
  BitWriter bw;
  bw.writeBits(1, 1);  // BFINAL=1
  bw.writeBits(2, 2);  // BTYPE=10 (dynamic Huffman)
  // HLIT = 257 (codes 0..256, all length 9 -> 257 * 2^-9 < 1, valid Kraft inequality, wait: must sum to 1?
  // Exact Kraft sum = 1: symbols 0..254 have len 8 (255/256), symbols 255 and 256 have len 9 (2/512 = 1/256) => sum = 1!).
  bw.writeBits(0, 5);   // HLIT = 257 - 257 = 0
  bw.writeBits(0, 5);   // HDIST = 1 - 1 = 0
  bw.writeBits(15, 4);  // HCLEN = 19 - 4 = 15
  // Code-length alphabet order: {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15}
  // Assign 2-bit codes to symbols 8 (code 00), 9 (code 01), 16 (code 10), 1 (code 11) -> Kraft sum = 4/4 = 1!
  uint8_t clLen[19] = {};
  clLen[0] = 2;   // sym 16 -> code 00 (wait: canonical assigns shortest symbols first: 1->00, 8->01, 9->10, 16->11)
  clLen[4] = 2;   // sym 8
  clLen[6] = 2;   // sym 9
  clLen[17] = 2;  // sym 1 (for dist[0]=1)
  for (int i = 0; i < 19; i++)
    bw.writeBits(clLen[i], 3);
  // Canonical 2-bit codes for sorted symbols {1, 8, 9, 16}: 1=00, 8=01, 9=10, 16=11
  auto emitCl = [&](uint32_t code2) { bw.writeBits(revBits(code2, 2), 2); };
  // Emit 255 copies of length 8: one '8' + 42 * (rep 6) + 1 * (rep 2? min is 3) -> 1 + 42*6 = 253, then two more '8' = 255!
  emitCl(1);  // sym 8 (count=1)
  for (int r = 0; r < 42; r++) {
    emitCl(3);           // sym 16 (repeat prev)
    bw.writeBits(3, 2);  // 3 + 3 = 6 copies
  }
  emitCl(1);  // sym 8 (count=254)
  emitCl(1);  // sym 8 (count=255, syms 0..254)
  emitCl(2);  // sym 9 (sym 255)
  emitCl(2);  // sym 9 (sym 256 = EOB)
  emitCl(0);  // sym 1 (dist[0] = 1)
  // Now emit data using canonical lit codes: 0..254 are 8-bit 0..254, 255 is 9-bit 510, 256 is 9-bit 511.
  for (size_t i = 0; i < len; i++) {
    uint32_t b = data[i];
    if (b < 255)
      bw.writeBits(revBits(b, 8), 8);
    else
      bw.writeBits(revBits(510u, 9), 9);
  }
  bw.writeBits(revBits(511u, 9), 9);  // EOB
  bw.flush();
  return bw.out;
}

struct ZipBuildEntry {
  std::string name;
  std::vector<uint8_t> raw;
  uint16_t method;  // 0=STORED, 8=DEFLATE (fixed), 9=DEFLATE (dynamic)
};

static bool writeZipFile(const std::string& path, const std::vector<ZipBuildEntry>& items) {
  std::vector<uint8_t> out;
  auto wr16 = [&](uint16_t v) {
    out.push_back((uint8_t)(v & 0xff));
    out.push_back((uint8_t)(v >> 8));
  };
  auto wr32 = [&](uint32_t v) {
    wr16((uint16_t)(v & 0xffff));
    wr16((uint16_t)(v >> 16));
  };
  struct CdInfo {
    std::string name;
    uint16_t method;
    uint32_t crc, compSz, uncompSz, localOff;
  };
  std::vector<CdInfo> cds;
  for (const auto& it : items) {
    uint32_t crc = zipCrc32(it.raw.data(), it.raw.size());
    std::vector<uint8_t> comp;
    uint16_t zipMethod = it.method == 0 ? 0 : 8;
    if (it.method == 0)
      comp = it.raw;
    else if (it.method == 8)
      comp = deflateFixed(it.raw.data(), it.raw.size());
    else
      comp = deflateDynamic(it.raw.data(), it.raw.size());
    uint32_t off = (uint32_t)out.size();
    wr32(0x04034b50u);
    wr16(20);
    wr16(0);
    wr16(zipMethod);
    wr16(0);
    wr16(0);
    wr32(crc);
    wr32((uint32_t)comp.size());
    wr32((uint32_t)it.raw.size());
    wr16((uint16_t)it.name.size());
    wr16(0);
    out.insert(out.end(), it.name.begin(), it.name.end());
    out.insert(out.end(), comp.begin(), comp.end());
    cds.push_back({it.name, zipMethod, crc, (uint32_t)comp.size(), (uint32_t)it.raw.size(), off});
  }
  uint32_t cdStart = (uint32_t)out.size();
  for (const auto& cd : cds) {
    wr32(0x02014b50u);
    wr16(20);
    wr16(20);
    wr16(0);
    wr16(cd.method);
    wr16(0);
    wr16(0);
    wr32(cd.crc);
    wr32(cd.compSz);
    wr32(cd.uncompSz);
    wr16((uint16_t)cd.name.size());
    wr16(0);
    wr16(0);
    wr16(0);
    wr16(0);
    wr32(0);
    wr32(cd.localOff);
    out.insert(out.end(), cd.name.begin(), cd.name.end());
  }
  uint32_t cdSize = (uint32_t)out.size() - cdStart;
  wr32(0x06054b50u);
  wr16(0);
  wr16(0);
  wr16((uint16_t)cds.size());
  wr16((uint16_t)cds.size());
  wr32(cdSize);
  wr32(cdStart);
  wr16(0);
  FILE* f = fopen(path.c_str(), "wb");
  if (!f)
    return false;
  bool ok = fwrite(out.data(), 1, out.size(), f) == out.size();
  fclose(f);
  return ok;
}

static int runJarTarget(const std::string& jarPath, const std::vector<std::string>& extraClassPaths,
                        const std::vector<std::string>& cliArgs, bool useJit, bool verifyIr, bool dumpIr);

static int runCoreFeatureTests(bool verifyIr, bool dumpIr = false) {
  // 1. Test JAR (STORED + DEFLATE fixed + DEFLATE dynamic + MANIFEST.MF + -jar & -cp).
  {
    ClassWriter wh("JarHelper");
    {
      ByteBuf c;
      c.put({0x1a, 0x10, 10, 0x68, 0x05, 0x60, 0xac});  // x * 10 + 2
      wh.addMethod(0x0009, "calc", "(I)I", 2, 1, std::move(c.b));
    }
    auto helperBytes = wh.finish();

    ClassWriter wa("JarApp");
    wa.addField(0x0009, "RESULT", "I");
    uint16_t fRes = wa.addMember(CP_Fieldref, "JarApp", "RESULT", "I");
    uint16_t hCalc = wa.addMember(CP_Methodref, "JarHelper", "calc", "(I)I");
    {
      ByteBuf c;
      c.put({0x07});  // 4
      c.op2(0xb8, hCalc);
      c.op2(0xb3, fRes);
      c.u1(0xb1);
      wa.addMethod(0x0009, "main", "([Ljava/lang/String;)V", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x07});
      c.op2(0xb8, hCalc);
      c.u1(0xac);
      wa.addMethod(0x0009, "getVal", "()I", 2, 0, std::move(c.b));
    }
    auto appBytes = wa.finish();
    std::string mf = "Manifest-Version: 1.0\r\nMain-Class: JarApp\r\n";
    std::vector<uint8_t> mfBytes(mf.begin(), mf.end());

    std::string jarPath = "tmp/jvm_self_test.jar";
    mkdir("tmp", 0755);
    if (!writeZipFile(jarPath, {{"META-INF/MANIFEST.MF", mfBytes, 0},
                                {"JarHelper.class", helperBytes, 8},
                                {"JarApp.class", appBytes, 9}}))
      return fprintf(stderr, "FAIL jar: failed to write %s\n", jarPath.c_str()), 1;

    // Test loading via -cp jar and running both interp & JIT.
    {
      JvmRuntime rt;
      initRuntimeStreams(rt);
      rt.addClassPath(jarPath);
      JClass* ac = rt.resolveClass("JarApp");
      if (!ac)
        return unlink(jarPath.c_str()), fprintf(stderr, "FAIL jar: resolveClass JarApp\n"), 1;
      rt.loadTransitive();
      JvmJit jit;
      if (!jit.compile(rt, verifyIr, false))
        return unlink(jarPath.c_str()), 1;
      JMethod* mGet = rt.findMethod(ac, "getVal", "()I");
      int32_t jv = (int32_t)((intptr_t (*)())mGet->jitFn)();
      if (jv != 42)
        return unlink(jarPath.c_str()), fprintf(stderr, "FAIL jar -cp: got %d expected 42\n", jv), 1;
      gHeap.freeAll();
    }
    // Test executing via -jar path (reads META-INF/MANIFEST.MF Main-Class).
    int rc = runJarTarget(jarPath, {}, {}, true, verifyIr, false);
    unlink(jarPath.c_str());
    if (rc != 0)
      return fprintf(stderr, "FAIL -jar execution\n"), 1;
  }

  // 2. Test Reflection + LineNumberTable Stack Traces + IO + Expanded JDK Collections/BigInteger/Regex.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);

    // Build ReflDemo class with SourceFile="ReflDemo.java" and LineNumberTable!
    ClassWriter wr("ReflDemo");
    wr.setSourceFile("ReflDemo.java");
    wr.addField(0x0001, "secret", "I");
    uint16_t oi = wr.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    uint16_t reCls = wr.addClass("java/lang/RuntimeException");
    uint16_t reInit = wr.addMember(CP_Methodref, "java/lang/RuntimeException", "<init>", "(Ljava/lang/String;)V");
    uint16_t sMsg = wr.addString("trace-test");
    {
      ByteBuf c;
      c.u1(0x2a);
      c.op2(0xb7, oi);
      c.u1(0xb1);
      wr.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b), {}, {{0, 10}});
    }
    {
      ByteBuf c;
      c.put({0x1b, 0x1c, 0x60, 0xac});
      wr.addMethod(0x0001, "add", "(II)I", 2, 3, std::move(c.b), {}, {{0, 20}});
    }
    {  // static void boom() { throw new RuntimeException("trace-test"); } at line 77
      ByteBuf c;
      c.op2(0xbb, reCls);
      c.u1(0x59);
      c.op2(0x13, sMsg);
      c.op2(0xb7, reInit);
      c.u1(0xbf);
      wr.addMethod(0x0009, "boom", "()V", 3, 0, std::move(c.b), {}, {{0, 77}});
    }
    uint16_t boomRef = wr.addMember(CP_Methodref, "ReflDemo", "boom", "()V");
    uint16_t getStRef = wr.addMember(CP_Methodref, "java/lang/Throwable", "getStackTrace", "()[Ljava/lang/StackTraceElement;");
    uint16_t steToStr = wr.addMember(CP_Methodref, "java/lang/StackTraceElement", "toString", "()Ljava/lang/String;");
    uint16_t nfeCls = wr.addClass("java/lang/NumberFormatException");
    uint16_t parseRef = wr.addMember(CP_Methodref, "java/lang/Integer", "parseInt", "(Ljava/lang/String;)I");
    {  // static int safeParse(String s) { int r=0; try { r=Integer.parseInt(s); } catch(NumberFormatException e){ r=7; } finally { r+=1; } return r; }
      ByteBuf c;
      c.put({0x03, 0x3c});  // loc1 = r = 0
      uint16_t tStart = (uint16_t)c.b.size();
      c.u1(0x2a);
      c.op2(0xb8, parseRef);
      c.u1(0x3c);
      uint16_t tEnd = (uint16_t)c.b.size();
      c.put({0x84, 1, 1});  // finally normal
      size_t skip = c.br(0xa7);
      uint16_t cStart = (uint16_t)c.b.size();
      c.put({0x4d, 0x10, 7, 0x3c});  // catch NFE: r = 7
      uint16_t cEnd = (uint16_t)c.b.size();
      c.put({0x84, 1, 1});  // finally after catch
      size_t skip2 = c.br(0xa7);
      uint16_t fAny = (uint16_t)c.b.size();
      c.put({0x4e, 0x84, 1, 1, 0x2d, 0xbf});  // finally-any: r += 1; athrow
      size_t retPc = c.b.size();
      c.put({0x1b, 0xac});
      c.patchBr(skip, retPc);
      c.patchBr(skip2, retPc);
      wr.addMethod(0x0009, "safeParse", "(Ljava/lang/String;)I", 3, 4, std::move(c.b),
                   {{tStart, tEnd, cStart, nfeCls}, {tStart, tEnd, fAny, 0}, {cStart, cEnd, fAny, 0}}, {{0, 50}});
    }
    {  // static String catchTrace() -> calls boom(), catches RuntimeException, returns e.getStackTrace()[0].toString()
      ByteBuf c;
      uint16_t ts = (uint16_t)c.b.size();
      c.op2(0xb8, boomRef);
      uint16_t te = (uint16_t)c.b.size();
      c.put({0x01, 0xb0});  // return null
      uint16_t hp = (uint16_t)c.b.size();
      c.op2(0xb6, getStRef);
      c.put({0x03, 0x32});
      c.op2(0xb6, steToStr);
      c.u1(0xb0);
      wr.addMethod(0x0009, "catchTrace", "()Ljava/lang/String;", 3, 1, std::move(c.b), {{ts, te, hp, reCls}}, {{0, 88}});
    }
    auto rdBytes = wr.finish();
    if (!rt.loadBytes(rdBytes.data(), rdBytes.size()))
      return fprintf(stderr, "FAIL ReflDemo load\n"), 1;

    JvmJit jit;
    if (!jit.compile(rt, verifyIr, false))
      return 1;

    // 2a. Verify Reflection API: Class.forName, newInstance, Field.setInt/getInt, Method.invoke!
    void* clsObj = jvmClassForName(jvmNewString("ReflDemo", 8));
    JVal out;
    std::vector<char> emptyRaw;
    tryBuiltinCall(rt, "java/lang/Class", "newInstance", "()Ljava/lang/Object;", {JVal::ofRef(clsObj)}, emptyRaw, out);
    void* inst = out.p();
    tryBuiltinCall(rt, "java/lang/Class", "getDeclaredField", "(Ljava/lang/String;)Ljava/lang/reflect/Field;",
                   {JVal::ofRef(clsObj), JVal::ofRef(jvmNewString("secret", 6))}, {'L'}, out);
    void* fld = out.p();
    jvmReflectFieldSetInt(fld, inst, 99);
    if (jvmReflectFieldGetInt(fld, inst) != 99)
      return fprintf(stderr, "FAIL reflection Field.getInt/setInt\n"), 1;
    JHeader* ptArr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Class;"), 2);
    ((JHeader**)(ptArr + 1))[0] = jvmClassObj(rt.clsPrimInt);
    ((JHeader**)(ptArr + 1))[1] = jvmClassObj(rt.clsPrimInt);
    tryBuiltinCall(rt, "java/lang/Class", "getMethod", "(Ljava/lang/String;[Ljava/lang/Class;)Ljava/lang/reflect/Method;",
                   {JVal::ofRef(clsObj), JVal::ofRef(jvmNewString("add", 3)), JVal::ofRef(ptArr)}, {'L', '['}, out);
    void* mObj = out.p();
    JHeader* invokeArgs = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Object;"), 2);
    ((void**)(invokeArgs + 1))[0] = jvmBoxInt(19);
    ((void**)(invokeArgs + 1))[1] = jvmBoxInt(23);
    void* invRes = jvmReflectMethodInvoke(mObj, inst, invokeArgs);
    if (jvmUnboxInt(invRes) != 42)
      return fprintf(stderr, "FAIL reflection Method.invoke: got %d\n", jvmUnboxInt(invRes)), 1;

    // 2b. Verify LineNumberTable stack trace in BOTH interpreter and JIT!
    JClass* rdc = rt.findClass("ReflDemo");
    JMethod* mTrace = rt.findMethod(rdc, "catchTrace", "()Ljava/lang/String;");
    if (!mTrace->jitFn)
      return fprintf(stderr, "FAIL JIT try/catch: ReflDemo.catchTrace was not JIT-compiled!\n"), 1;
    void* jTr = ((void* (*)())mTrace->jitFn)();
    std::string jTrStr = objectToStdString(jTr);
    if (jTrStr != "ReflDemo.boom(ReflDemo.java:77)")
      return fprintf(stderr, "FAIL JIT stack trace: got '%s'\n", jTrStr.c_str()), 1;
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    std::string iTrStr = objectToStdString(interpret(rt, *rdc, *mTrace, {}).p());
    rt.jitEnabled = savedJit;
    if (iTrStr != "ReflDemo.boom(ReflDemo.java:77)")
      return fprintf(stderr, "FAIL Interp stack trace: got '%s'\n", iTrStr.c_str()), 1;

    // 2b2. Verify JIT try/catch/finally (safeParse with host-throwing Integer.parseInt + catchType==0 finally)!
    JMethod* mSp = rt.findMethod(rdc, "safeParse", "(Ljava/lang/String;)I");
    if (!mSp->jitFn)
      return fprintf(stderr, "FAIL JIT try/catch/finally: safeParse not JIT-compiled!\n"), 1;
    auto jitSp = (intptr_t (*)(void*))mSp->jitFn;
    if ((int32_t)jitSp(jvmNewString("12", 2)) != 13 || (int32_t)jitSp(jvmNewString("nope", 4)) != 8)
      return fprintf(stderr, "FAIL JIT safeParse try/catch/finally!\n"), 1;

    // 2c. Verify java/io/* FileWriter + BufferedReader temp file round-trip & ByteArrayOutputStream!
    mkdir("tmp", 0755);
    std::string ioPath = "tmp/jvm_io_test.txt";
    {
      JHeader* fw = jvmNewObjRaw(rt.clsFileWriter);
      JHeader* pStr = jvmNewString(ioPath.data(), ioPath.size());
      tryBuiltinCall(rt, "java/io/FileWriter", "<init>", "(Ljava/lang/String;)V", {JVal::ofRef(fw), JVal::ofRef(pStr)}, {'L'}, out);
      tryBuiltinCall(rt, "java/io/FileWriter", "write", "(Ljava/lang/String;)V",
                     {JVal::ofRef(fw), JVal::ofRef(jvmNewString("line1\nline2\n", 12))}, {'L'}, out);
      tryBuiltinCall(rt, "java/io/FileWriter", "close", "()V", {JVal::ofRef(fw)}, {}, out);

      JHeader* fr = jvmNewObjRaw(rt.clsFileReader);
      tryBuiltinCall(rt, "java/io/FileReader", "<init>", "(Ljava/lang/String;)V", {JVal::ofRef(fr), JVal::ofRef(pStr)}, {'L'}, out);
      JHeader* br = jvmNewObjRaw(rt.clsBufferedReader);
      tryBuiltinCall(rt, "java/io/BufferedReader", "<init>", "(Ljava/io/Reader;)V", {JVal::ofRef(br), JVal::ofRef(fr)}, {'L'}, out);
      std::string l1 = objectToStdString(jvmBufferedReaderReadLine(br));
      std::string l2 = objectToStdString(jvmBufferedReaderReadLine(br));
      void* l3 = jvmBufferedReaderReadLine(br);
      tryBuiltinCall(rt, "java/io/BufferedReader", "close", "()V", {JVal::ofRef(br)}, {}, out);
      if (l1 != "line1" || l2 != "line2" || l3 != nullptr)
        return unlink(ioPath.c_str()), fprintf(stderr, "FAIL FileWriter/BufferedReader: '%s' '%s'\n", l1.c_str(), l2.c_str()), 1;

      JHeader* jf = jvmNewObjRaw(rt.clsFile);
      tryBuiltinCall(rt, "java/io/File", "<init>", "(Ljava/lang/String;)V", {JVal::ofRef(jf), JVal::ofRef(pStr)}, {'L'}, out);
      tryBuiltinCall(rt, "java/io/File", "exists", "()Z", {JVal::ofRef(jf)}, {}, out);
      if (!out.i())
        return unlink(ioPath.c_str()), fprintf(stderr, "FAIL File.exists\n"), 1;
      tryBuiltinCall(rt, "java/io/File", "delete", "()Z", {JVal::ofRef(jf)}, {}, out);
      tryBuiltinCall(rt, "java/io/File", "exists", "()Z", {JVal::ofRef(jf)}, {}, out);
      if (out.i())
        return fprintf(stderr, "FAIL File.delete\n"), 1;

      JHeader* baos = jvmNewObjRaw(rt.clsByteArrayOutputStream);
      tryBuiltinCall(rt, "java/io/ByteArrayOutputStream", "<init>", "()V", {JVal::ofRef(baos)}, {}, out);
      for (char ch : std::string("rivr-io"))
        tryBuiltinCall(rt, "java/io/ByteArrayOutputStream", "write", "(I)V", {JVal::ofRef(baos), JVal::ofInt(ch)}, {'I'}, out);
      tryBuiltinCall(rt, "java/io/ByteArrayOutputStream", "toString", "()Ljava/lang/String;", {JVal::ofRef(baos)}, {}, out);
      if (objectToStdString(out.p()) != "rivr-io")
        return fprintf(stderr, "FAIL ByteArrayOutputStream\n"), 1;
    }

    // 2d. Verify PriorityQueue, TreeMap, LinkedList, ArrayDeque, Collections.sort, Optional, StringTokenizer!
    {
      JHeader* pq = jvmNewObjRaw(rt.clsPriorityQueue);
      jvmPqInit(pq, 11, nullptr);
      for (int v : {30, 10, 50, 20, 40})
        jvmPqOffer(pq, jvmBoxInt(v));
      for (int exp : {10, 20, 30, 40, 50})
        if (jvmUnboxInt(jvmPqPoll(pq)) != exp)
          return fprintf(stderr, "FAIL PriorityQueue\n"), 1;

      JHeader* tm = jvmNewObjRaw(rt.clsTreeMap);
      for (const char* k : {"delta", "alpha", "charlie", "bravo"})
        jvmTmPut(tm, jvmNewString(k, strlen(k)), jvmBoxInt((int32_t)strlen(k)));
      if (objectToStdString(jvmTmFirstKey(tm)) != "alpha" || objectToStdString(jvmTmLastKey(tm)) != "delta" || tmBody(tm)->size != 4)
        return fprintf(stderr, "FAIL TreeMap first/last/size\n"), 1;
      void* ks = jvmTmExtractList(tm, false);
      if (objectToStdString(jvmAlGet(ks, 1)) != "bravo" || objectToStdString(jvmAlGet(ks, 2)) != "charlie")
        return fprintf(stderr, "FAIL TreeMap keySet order\n"), 1;
      jvmTmRemove(tm, jvmNewString("bravo", 5));
      if (tmBody(tm)->size != 3)
        return fprintf(stderr, "FAIL TreeMap remove\n"), 1;

      JHeader* ll = jvmNewObjRaw(rt.clsLinkedList);
      jvmDqInit(ll, 4);
      jvmDqAddLast(ll, jvmBoxInt(2));
      jvmDqAddFirst(ll, jvmBoxInt(1));
      jvmDqAddLast(ll, jvmBoxInt(3));
      if (jvmUnboxInt(jvmDqRemoveFirst(ll)) != 1 || jvmUnboxInt(jvmDqRemoveLast(ll)) != 3 || jvmUnboxInt(jvmDqGet(ll, 0)) != 2)
        return fprintf(stderr, "FAIL LinkedList\n"), 1;

      JHeader* ad = jvmNewObjRaw(rt.clsArrayDeque);
      jvmDqInit(ad, 4);
      jvmDqAddFirst(ad, jvmBoxInt(10));
      jvmDqAddFirst(ad, jvmBoxInt(20));
      if (jvmUnboxInt(jvmDqPeekFirst(ad)) != 20 || jvmUnboxInt(jvmDqRemoveFirst(ad)) != 20 || jvmUnboxInt(jvmDqRemoveFirst(ad)) != 10)
        return fprintf(stderr, "FAIL ArrayDeque\n"), 1;

      JHeader* list = jvmNewObjRaw(rt.clsArrayList);
      jvmAlInit(list, 5);
      for (int v : {4, 1, 5, 2, 3})
        jvmAlAdd(list, jvmBoxInt(v));
      jvmCollectionsSort(list, nullptr);
      for (int i = 0; i < 5; i++)
        if (jvmUnboxInt(jvmAlGet(list, i)) != i + 1)
          return fprintf(stderr, "FAIL Collections.sort\n"), 1;

      tryBuiltinCall(rt, "java/util/Optional", "of", "(Ljava/lang/Object;)Ljava/util/Optional;", {JVal::ofRef(jvmBoxInt(77))}, {'L'}, out);
      void* opt1 = out.p();
      tryBuiltinCall(rt, "java/util/Optional", "get", "()Ljava/lang/Object;", {JVal::ofRef(opt1)}, {}, out);
      if (jvmUnboxInt(out.p()) != 77)
        return fprintf(stderr, "FAIL Optional.of/get\n"), 1;
      tryBuiltinCall(rt, "java/util/Optional", "empty", "()Ljava/util/Optional;", {}, {}, out);
      void* optE = out.p();
      tryBuiltinCall(rt, "java/util/Optional", "orElse", "(Ljava/lang/Object;)Ljava/lang/Object;", {JVal::ofRef(optE), JVal::ofRef(jvmBoxInt(99))}, {'L'}, out);
      if (jvmUnboxInt(out.p()) != 99)
        return fprintf(stderr, "FAIL Optional.empty/orElse\n"), 1;
    }

    // 2e. Verify BigInteger (2^128, Knuth D div/rem, gcd, hex toString)!
    {
      JHeader* two = jvmBigIntValueOf(2);
      JHeader* p128 = jvmBigIntPow(two, 128);
      if (jvmBigIntToStdString(p128, 10) != "340282366920938463463374607431768211456")
        return fprintf(stderr, "FAIL BigInteger 2^128: got %s\n", jvmBigIntToStdString(p128, 10).c_str()), 1;
      if (jvmBigIntToStdString(p128, 16) != "100000000000000000000000000000000")
        return fprintf(stderr, "FAIL BigInteger hex\n"), 1;
      JHeader* a = jvmNewObjRaw(rt.clsBigInteger);
      JHeader* b = jvmNewObjRaw(rt.clsBigInteger);
      jvmBigIntInitStr(a, jvmNewString("123456789012345678901234567890", 30), 10);
      jvmBigIntInitStr(b, jvmNewString("987654321098765432109876543210", 30), 10);
      JHeader* g = jvmBigIntGcd(a, b);
      if (jvmBigIntToStdString(g, 10) != "9000000000900000000090")
        return fprintf(stderr, "FAIL BigInteger gcd: got %s\n", jvmBigIntToStdString(g, 10).c_str()), 1;
      JHeader* q = jvmBigIntDiv(b, a);
      JHeader* r = jvmBigIntRem(b, a);
      JHeader* chk = jvmBigIntAdd(jvmBigIntMul(q, a), r);
      if (jvmBigIntCompareTo(chk, b) != 0)
        return fprintf(stderr, "FAIL BigInteger div/rem identity\n"), 1;
    }

    // 2f. Verify Pattern / Matcher (groups, find, matches, replaceAll)!
    {
      void* pat = jvmPatternCompile(jvmNewString("(\\w+)=(\\d+)", 11), 0);
      void* mat = jvmPatternMatcher(pat, jvmNewString("a=10, foo=42, bar=99", 20));
      if (!jvmMatcherFind(mat, -1) || objectToStdString(jvmMatcherGroup(mat, 1)) != "a" || objectToStdString(jvmMatcherGroup(mat, 2)) != "10")
        return fprintf(stderr, "FAIL Pattern/Matcher find #1\n"), 1;
      if (!jvmMatcherFind(mat, -1) || objectToStdString(jvmMatcherGroup(mat, 1)) != "foo" || objectToStdString(jvmMatcherGroup(mat, 2)) != "42")
        return fprintf(stderr, "FAIL Pattern/Matcher find #2\n"), 1;
      void* rep = jvmMatcherReplace(mat, jvmNewString("$1:$2", 5), true);
      if (objectToStdString(rep) != "a:10, foo:42, bar:99")
        return fprintf(stderr, "FAIL Pattern/Matcher replaceAll: got '%s'\n", objectToStdString(rep).c_str()), 1;
    }

    gHeap.freeAll();
  }

  // 3. Test Multi-Threading: 4 threads * 10,000 synchronized increments == 40,000 + wait/notify producer-consumer!
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);

    // Counter class with ACC_SYNCHRONIZED inc() and wait/notify producer-consumer methods.
    ClassWriter wc("SyncCounter");
    wc.addField(0x0001, "count", "I");
    wc.addField(0x0001, "slot", "I");
    wc.addField(0x0001, "full", "Z");
    uint16_t oi = wc.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    uint16_t fCnt = wc.addMember(CP_Fieldref, "SyncCounter", "count", "I");
    uint16_t fSlot = wc.addMember(CP_Fieldref, "SyncCounter", "slot", "I");
    uint16_t fFull = wc.addMember(CP_Fieldref, "SyncCounter", "full", "Z");
    uint16_t objWait = wc.addMember(CP_Methodref, "java/lang/Object", "wait", "()V");
    uint16_t objNotify = wc.addMember(CP_Methodref, "java/lang/Object", "notifyAll", "()V");
    {
      ByteBuf c;
      c.u1(0x2a);
      c.op2(0xb7, oi);
      c.u1(0xb1);
      wc.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
    }
    {  // synchronized void inc() { this.count++; } (flags = ACC_PUBLIC | ACC_SYNCHRONIZED = 0x0021)
      ByteBuf c;
      c.put({0x2a, 0x59});
      c.op2(0xb4, fCnt);
      c.put({0x04, 0x60});
      c.op2(0xb5, fCnt);
      c.u1(0xb1);
      wc.addMethod(0x0021, "inc", "()V", 3, 1, std::move(c.b));
    }
    {  // synchronized void put(int v) { while (full) wait(); slot = v; full = true; notifyAll(); }
      ByteBuf c;
      size_t lp = c.b.size();
      c.u1(0x2a);
      c.op2(0xb4, fFull);
      size_t brDone = c.br(0x99);  // ifeq
      c.u1(0x2a);
      c.op2(0xb6, objWait);
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brDone, c.b.size());
      c.put({0x2a, 0x1b});
      c.op2(0xb5, fSlot);
      c.put({0x2a, 0x04});
      c.op2(0xb5, fFull);
      c.u1(0x2a);
      c.op2(0xb6, objNotify);
      c.u1(0xb1);
      wc.addMethod(0x0021, "put", "(I)V", 3, 2, std::move(c.b));
    }
    {  // synchronized int take() { while (!full) wait(); int v = slot; full = false; notifyAll(); return v; }
      ByteBuf c;
      size_t lp = c.b.size();
      c.u1(0x2a);
      c.op2(0xb4, fFull);
      size_t brReady = c.br(0x9a);  // ifne
      c.u1(0x2a);
      c.op2(0xb6, objWait);
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brReady, c.b.size());
      c.u1(0x2a);
      c.op2(0xb4, fSlot);
      c.u1(0x3c);  // loc1 = v
      c.put({0x2a, 0x03});
      c.op2(0xb5, fFull);
      c.u1(0x2a);
      c.op2(0xb6, objNotify);
      c.put({0x1b, 0xac});
      wc.addMethod(0x0021, "take", "()I", 3, 2, std::move(c.b));
    }
    auto scBytes = wc.finish();

    // WorkerThread extends Thread: run() calls counter.inc() 10,000 times!
    ClassWriter wt("WorkerThread", "java/lang/Thread");
    wt.addField(0x0001, "ctr", "LSyncCounter;");
    uint16_t thInit = wt.addMember(CP_Methodref, "java/lang/Thread", "<init>", "()V");
    uint16_t fCtr = wt.addMember(CP_Fieldref, "WorkerThread", "ctr", "LSyncCounter;");
    uint16_t mInc = wt.addMember(CP_Methodref, "SyncCounter", "inc", "()V");
    {
      ByteBuf c;
      c.u1(0x2a);
      c.op2(0xb7, thInit);
      c.put({0x2a, 0x2b});
      c.op2(0xb5, fCtr);
      c.u1(0xb1);
      wt.addMethod(0x0001, "<init>", "(LSyncCounter;)V", 2, 2, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x03, 0x3c});  // i = 0
      size_t lp = c.b.size();
      c.u1(0x1b);
      c.put({0x11, 0x27, 0x10});  // sipush 10000
      size_t brEnd = c.br(0xa2);  // if_icmpge
      c.u1(0x2a);
      c.op2(0xb4, fCtr);
      c.op2(0xb6, mInc);
      c.put({0x84, 1, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      c.u1(0xb1);
      wt.addMethod(0x0001, "run", "()V", 3, 2, std::move(c.b));
    }
    auto wtBytes = wt.finish();

    // ProducerThread extends Thread: puts 1..50 into SyncCounter!
    ClassWriter wp("ProdThread", "java/lang/Thread");
    wp.addField(0x0001, "ctr", "LSyncCounter;");
    uint16_t ptInit = wp.addMember(CP_Methodref, "java/lang/Thread", "<init>", "()V");
    uint16_t pfCtr = wp.addMember(CP_Fieldref, "ProdThread", "ctr", "LSyncCounter;");
    uint16_t mPut = wp.addMember(CP_Methodref, "SyncCounter", "put", "(I)V");
    {
      ByteBuf c;
      c.u1(0x2a);
      c.op2(0xb7, ptInit);
      c.put({0x2a, 0x2b});
      c.op2(0xb5, pfCtr);
      c.u1(0xb1);
      wp.addMethod(0x0001, "<init>", "(LSyncCounter;)V", 2, 2, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x04, 0x3c});  // i = 1
      size_t lp = c.b.size();
      c.put({0x1b, 0x10, 50});
      size_t brEnd = c.br(0xa3);  // if_icmpgt
      c.u1(0x2a);
      c.op2(0xb4, pfCtr);
      c.u1(0x1b);
      c.op2(0xb6, mPut);
      c.put({0x84, 1, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      c.u1(0xb1);
      wp.addMethod(0x0001, "run", "()V", 3, 2, std::move(c.b));
    }
    auto wpBytes = wp.finish();

    if (!rt.loadBytes(scBytes.data(), scBytes.size()) || !rt.loadBytes(wtBytes.data(), wtBytes.size()) ||
        !rt.loadBytes(wpBytes.data(), wpBytes.size()))
      return fprintf(stderr, "FAIL thread test class load\n"), 1;

    JvmJit jit;
    if (!jit.compile(rt, verifyIr, false))
      return 1;

    JClass* scc = rt.findClass("SyncCounter");
    JClass* wtc = rt.findClass("WorkerThread");
    JClass* wpc = rt.findClass("ProdThread");
    JHeader* ctr = jvmNewObjRaw(scc);
    invokeMethod(rt, *scc, *rt.findMethod(scc, "<init>", "()V"), {JVal::ofRef(ctr)});

    // Spawn 4 worker threads, each doing 10,000 synchronized increments!
    JHeader* threads[4];
    for (int t = 0; t < 4; t++) {
      threads[t] = jvmNewObjRaw(wtc);
      invokeMethod(rt, *wtc, *rt.findMethod(wtc, "<init>", "(LSyncCounter;)V"), {JVal::ofRef(threads[t]), JVal::ofRef(ctr)});
      jvmThreadStart(threads[t]);
    }
    for (int t = 0; t < 4; t++)
      jvmThreadJoin(threads[t], 0);
    int32_t finalCnt = 0;
    JField* cntFld = rt.findField(scc, "count");
    memcpy(&finalCnt, (uint8_t*)ctr + cntFld->offset, 4);
    if (finalCnt != 40000)
      return fprintf(stderr, "FAIL multi-thread synchronized counter: got %d expected 40000\n", finalCnt), 1;

    // Producer-Consumer wait()/notifyAll() test!
    JHeader* prod = jvmNewObjRaw(wpc);
    invokeMethod(rt, *wpc, *rt.findMethod(wpc, "<init>", "(LSyncCounter;)V"), {JVal::ofRef(prod), JVal::ofRef(ctr)});
    jvmThreadStart(prod);
    JMethod* mTake = rt.findMethod(scc, "take", "()I");
    int32_t sum = 0;
    for (int i = 1; i <= 50; i++)
      sum += invokeMethod(rt, *scc, *mTake, {JVal::ofRef(ctr)}).i();
    jvmThreadJoin(prod, 0);
    if (sum != 1275)
      return fprintf(stderr, "FAIL wait/notify producer-consumer: got %d expected 1275\n", sum), 1;

    gThreadStates.clear();
    gHeap.freeAll();
  }

  // 4. SOTA JIT Optimization Verification: Outer-Loop Lockstep SIMD (early-exit + helper inline),
  //    BCE (offsets -1/+1, two-pointer reverse, OOB slow-loop fallback), inline newarray/ArrayList/Iterator/Random.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("OptTest");
    uint16_t c2 = cw.addDouble(2.0), c15 = cw.addDouble(1.5), c4 = cw.addDouble(4.0);
    uint16_t c025 = cw.addDouble(0.25);
    uint16_t mEvalA = cw.addMember(CP_Methodref, "OptTest", "evalA", "(II)D");
    uint16_t cAl = cw.addClass("java/util/ArrayList");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "(I)V");
    uint16_t mListAdd = cw.addMember(CP_InterfaceMethodref, "java/util/List", "add", "(Ljava/lang/Object;)Z");
    uint16_t mListGet = cw.addMember(CP_InterfaceMethodref, "java/util/List", "get", "(I)Ljava/lang/Object;");
    uint16_t mListSize = cw.addMember(CP_InterfaceMethodref, "java/util/List", "size", "()I");
    uint16_t mListItr = cw.addMember(CP_InterfaceMethodref, "java/util/List", "iterator", "()Ljava/util/Iterator;");
    uint16_t mItrHas = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "hasNext", "()Z");
    uint16_t mItrNext = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t cRng = cw.addClass("java/util/Random");
    uint16_t mRngInit = cw.addMember(CP_Methodref, "java/util/Random", "<init>", "(J)V");
    uint16_t mRngNextB = cw.addMember(CP_Methodref, "java/util/Random", "nextInt", "(I)I");

    // 4a. Pure static helper evalA(int i, int j) = 1.0 / ((i+j)*(i+j+1)/2 + i + 1)
    {
      ByteBuf c;
      c.put({0x1a, 0x1b, 0x60, 0x3d});  // ij = i + j (loc2)
      c.put({0x0f, 0x1c, 0x1c, 0x04, 0x60, 0x68, 0x05, 0x6c, 0x1a, 0x60, 0x04, 0x60, 0x87, 0x6f, 0xaf});
      cw.addMethod(0x0009, "evalA", "(II)D", 6, 3, std::move(c.b));
    }

    // 4b. Outer-loop SIMD (no early exit + static helper + uniform daload + post-loop BCE store):
    //     static void matvec(int n, double[] v, double[] av)
    {
      ByteBuf c;
      c.put({0x03, 0x3e});  // i = 0 (loc3)
      size_t oHdr = c.b.size();
      c.put({0x1d, 0x1a});
      size_t brOEnd = c.br(0xa2);  // if i >= n goto end
      c.put({0x0e, 0x39, 4});      // sum = 0.0 (loc4,5)
      c.put({0x03, 0x36, 6});      // j = 0 (loc6)
      size_t iHdr = c.b.size();
      c.put({0x15, 6, 0x1a});
      size_t brIEnd = c.br(0xa2);  // if j >= n goto iExit
      c.put({0x18, 4, 0x1d, 0x15, 6});
      c.op2(0xb8, mEvalA);
      c.put({0x2b, 0x15, 6, 0x31, 0x6b, 0x63, 0x39, 4});
      c.put({0x84, 6, 1});
      c.patchBr(c.br(0xa7), iHdr);
      c.patchBr(brIEnd, c.b.size());
      c.put({0x2c, 0x1d, 0x18, 4, 0x52});  // av[i] = sum
      c.put({0x84, 3, 1});
      c.patchBr(c.br(0xa7), oHdr);
      c.patchBr(brOEnd, c.b.size());
      c.u1(0xb1);
      cw.addMethod(0x0009, "matvec", "(I[D[D)V", 8, 7, std::move(c.b));
    }

    // 4c. Outer-loop lockstep SIMD WITH early exit (Mandelbrot escape-time loop):
    //     static int escapeCount(int n)
    //     loc0=n, loc1..2=inv, loc3=inside, loc4=y, loc5..6=ci, loc7=x, loc8..9=cr,
    //     loc10..11=zr, loc12..13=zi, loc14=escaped, loc15=k, loc16..17=tr, loc18..19=ti
    {
      ByteBuf c;
      c.op2(0x14, c2);
      c.put({0x1a, 0x87, 0x6f, 0x48});  // inv = 2.0 / n (loc1)
      c.put({0x03, 0x3e});              // inside = 0 (loc3)
      c.put({0x03, 0x36, 4});           // y = 0 (loc4)
      size_t yHdr = c.b.size();
      c.put({0x15, 4, 0x1a});
      size_t brYEnd = c.br(0xa2);
      c.put({0x15, 4, 0x87, 0x27, 0x6b, 0x0f, 0x67, 0x39, 5});  // ci = y * inv - 1.0 (loc5)
      c.put({0x03, 0x36, 7});                                   // x = 0 (loc7)
      size_t xHdr = c.b.size();
      c.put({0x15, 7, 0x1a});
      size_t brXEnd = c.br(0xa2);
      c.put({0x15, 7, 0x87, 0x27, 0x6b});
      c.op2(0x14, c15);
      c.put({0x67, 0x39, 8});                   // cr = x * inv - 1.5 (loc8)
      c.put({0x0e, 0x39, 10, 0x0e, 0x39, 12});  // zr=0, zi=0
      c.put({0x03, 0x36, 14, 0x03, 0x36, 15});  // escaped=0, k=0
      size_t kHdr = c.b.size();
      c.put({0x15, 15, 0x10, 50});
      size_t brKEnd = c.br(0xa2);
      c.put({0x18, 10, 0x18, 10, 0x6b, 0x18, 12, 0x18, 12, 0x6b, 0x67, 0x18, 8, 0x63, 0x39, 16});  // tr
      c.op2(0x14, c2);
      c.put({0x18, 10, 0x6b, 0x18, 12, 0x6b, 0x18, 5, 0x63, 0x39, 18});  // ti
      c.put({0x18, 16, 0x39, 10, 0x18, 18, 0x39, 12});                   // zr=tr; zi=ti
      c.put({0x18, 10, 0x18, 10, 0x6b, 0x18, 12, 0x18, 12, 0x6b, 0x63});
      c.op2(0x14, c4);
      c.u1(0x97);                  // dcmpl
      size_t brCont = c.br(0x9e);  // ifle cont
      c.put({0x04, 0x36, 14});     // escaped = 1
      size_t brEsc = c.br(0xa7);   // goto kExit
      c.patchBr(brCont, c.b.size());
      c.put({0x84, 15, 1});
      c.patchBr(c.br(0xa7), kHdr);
      size_t kExit = c.b.size();
      c.patchBr(brKEnd, kExit);
      c.patchBr(brEsc, kExit);
      c.put({0x15, 14});
      size_t brNoInc = c.br(0x9a);  // ifne skip
      c.put({0x84, 3, 1});          // inside++
      c.patchBr(brNoInc, c.b.size());
      c.put({0x84, 7, 1});
      c.patchBr(c.br(0xa7), xHdr);
      c.patchBr(brXEnd, c.b.size());
      c.put({0x84, 4, 1});
      c.patchBr(c.br(0xa7), yHdr);
      c.patchBr(brYEnd, c.b.size());
      c.put({0x1d, 0xac});
      cw.addMethod(0x0009, "escapeCount", "(I)I", 10, 20, std::move(c.b));
    }

    // 4d. BCE with offsets -1/+1 (SOR stencil) + two-pointer reverse + inline newarray + ArrayList/Iterator/Random:
    //     static int bceAndColl(int n)
    {
      ByteBuf c;
      // int[] q = new int[8] (inline constant small newarray!)
      c.put({0x10, 8, 0xbc, 10, 0x4c});  // loc1 = q
      c.put({0x03, 0x3d});               // i = 0 (loc2)
      size_t lp1 = c.b.size();
      c.put({0x1c, 0x10, 8});
      size_t br1 = c.br(0xa2);
      c.put({0x2b, 0x1c, 0x1c, 0x4f, 0x84, 2, 1});
      c.patchBr(c.br(0xa7), lp1);
      c.patchBr(br1, c.b.size());
      // Two-pointer reverse: i=1, j=6; do { t=q[i]; q[i]=q[j]; q[j]=t; i++; j--; } while (i < j);
      c.put({0x04, 0x3d, 0x10, 6, 0x3e});  // i=1 (loc2), j=6 (loc3)
      size_t lp2 = c.b.size();
      c.put({0x2b, 0x1c, 0x2e, 0x36, 4});           // t = q[i]
      c.put({0x2b, 0x1c, 0x2b, 0x1d, 0x2e, 0x4f});  // q[i] = q[j]
      c.put({0x2b, 0x1d, 0x15, 4, 0x4f});           // q[j] = t
      c.put({0x84, 2, 1, 0x84, 3, (uint8_t)-1});    // i++, j--
      c.put({0x1c, 0x1d});
      c.patchBr(c.br(0xa1), lp2);  // if_icmplt lp2

      // SOR stencil with offsets -1/+1 on double[n]:
      c.put({0x1a, 0xbc, 7, 0x3a, 5});  // loc5 = double[n]
      c.put({0x03, 0x3d});
      size_t lp3 = c.b.size();
      c.put({0x1c, 0x1a});
      size_t br3 = c.br(0xa2);
      c.put({0x19, 5, 0x1c, 0x1c, 0x87, 0x52, 0x84, 2, 1});
      c.patchBr(c.br(0xa7), lp3);
      c.patchBr(br3, c.b.size());
      c.put({0x04, 0x3d});  // j = 1
      size_t lp4 = c.b.size();
      c.put({0x1c, 0x1a, 0x04, 0x64});
      size_t br4 = c.br(0xa2);  // if j >= n - 1
      c.put({0x19, 5, 0x1c});
      c.op2(0x14, c025);
      c.put({0x19, 5, 0x1c, 0x04, 0x64, 0x31, 0x19, 5, 0x1c, 0x04, 0x60, 0x31, 0x63, 0x6b, 0x52});
      c.put({0x84, 2, 1});
      c.patchBr(c.br(0xa7), lp4);
      c.patchBr(br4, c.b.size());

      // ArrayList + Iterator + Integer.valueOf/intValue + Random.nextInt(10000):
      c.op2(0xbb, cAl);
      c.put({0x59, 0x1a});
      c.op2(0xb7, mAlInit);
      c.put({0x3a, 6});  // loc6 = list
      c.op2(0xbb, cRng);
      c.put({0x59, 0x10, 42, 0x85});
      c.op2(0xb7, mRngInit);
      c.put({0x3a, 7});  // loc7 = rng
      c.put({0x03, 0x3d});
      size_t lp5 = c.b.size();
      c.put({0x1c, 0x1a});
      size_t br5 = c.br(0xa2);
      c.put({0x19, 6, 0x19, 7, 0x11, 0x27, 0x10});
      c.op2(0xb6, mRngNextB);
      c.op2(0xb8, mBoxI);
      c.op2(0xb9, mListAdd);
      c.put({0x02, 0x00, 0x57, 0x84, 2, 1});
      c.patchBr(c.br(0xa7), lp5);
      c.patchBr(br5, c.b.size());

      // Iterate with Iterator + intValue + List.get + List.size
      c.put({0x03, 0x36, 8});  // sum = 0 (loc8)
      c.put({0x19, 6});
      c.op2(0xb9, mListItr);
      c.put({0x01, 0x00, 0x3a, 9});  // loc9 = itr
      size_t lp6 = c.b.size();
      c.put({0x19, 9});
      c.op2(0xb9, mItrHas);
      c.put({0x01, 0x00});
      size_t br6 = c.br(0x99);
      c.put({0x15, 8, 0x19, 9});
      c.op2(0xb9, mItrNext);
      c.put({0x01, 0x00});
      c.op2(0xb6, mUnboxI);
      c.put({0x60, 0x36, 8});
      c.patchBr(c.br(0xa7), lp6);
      c.patchBr(br6, c.b.size());

      // Return sum + q[1]*100 + (int)d[n/2] + list.size() + ((Integer)list.get(0)).intValue()
      c.put({0x15, 8, 0x2b, 0x04, 0x2e, 0x10, 100, 0x68, 0x60});
      c.put({0x19, 5, 0x1a, 0x05, 0x6c, 0x31, 0x8e, 0x60});
      c.put({0x19, 6});
      c.op2(0xb9, mListSize);
      c.put({0x01, 0x00, 0x60});
      c.put({0x19, 6, 0x03});
      c.op2(0xb9, mListGet);
      c.put({0x02, 0x00});
      c.op2(0xb6, mUnboxI);
      c.put({0x60, 0xac});
      cw.addMethod(0x0009, "bceAndColl", "(I)I", 10, 10, std::move(c.b));
    }

    auto bytes = cw.finish();
    if (!rt.loadBytes(bytes.data(), bytes.size()))
      return fprintf(stderr, "FAIL OptTest class load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (jit.simdF64Lanes >= 2 && jit.simdOuterCount < 2)
      return fprintf(stderr, "FAIL OptTest: expected >=2 outer-loop SIMD loops, got %u\n", jit.simdOuterCount), 1;
    if (jit.bceLoopCount < 3)
      return fprintf(stderr, "FAIL OptTest: expected >=3 BCE loops, got %u\n", jit.bceLoopCount), 1;
    JClass* oc = rt.findClass("OptTest");
    JMethod* mMv = rt.findMethod(oc, "matvec", "(I[D[D)V");
    JMethod* mEsc = rt.findMethod(oc, "escapeCount", "(I)I");
    JMethod* mBc = rt.findMethod(oc, "bceAndColl", "(I)I");
    if (!mMv->jitFn || !mEsc->jitFn || !mBc->jitFn)
      return fprintf(stderr, "FAIL OptTest methods not JIT-compiled\n"), 1;

    // Verify Mandelbrot outer-loop SIMD (both n=16 and non-multiple n=19!).
    auto jitEsc = (intptr_t (*)(intptr_t))mEsc->jitFn;
    for (int sz : {5, 16, 19, 37}) {
      int32_t iv = interpret(rt, *oc, *mEsc, {JVal::ofInt(sz)}).i();
      int32_t jv = (int32_t)jitEsc(sz);
      if (iv != jv)
        return fprintf(stderr, "FAIL OptTest.escapeCount(%d): interp=%d jit=%d\n", sz, iv, jv), 1;
    }

    // Verify SpectralNorm outer-loop SIMD (non-aliased AND aliased v==av, non-multiple n=19!).
    auto jitMv = (void (*)(intptr_t, void*, void*))mMv->jitFn;
    for (int sz : {7, 16, 19}) {
      for (int aliased : {0, 1}) {
        JHeader* v1 = (JHeader*)jvmNewArray(7, sz);
        JHeader* av1 = aliased ? v1 : (JHeader*)jvmNewArray(7, sz);
        JHeader* v2 = (JHeader*)jvmNewArray(7, sz);
        JHeader* av2 = aliased ? v2 : (JHeader*)jvmNewArray(7, sz);
        for (int i = 0; i < sz; i++)
          ((double*)(v1 + 1))[i] = ((double*)(v2 + 1))[i] = 1.0 + 0.1 * i;
        interpret(rt, *oc, *mMv, {JVal::ofInt(sz), JVal::ofRef(v1), JVal::ofRef(av1)});
        jitMv(sz, v2, av2);
        for (int i = 0; i < sz; i++) {
          uint64_t b1 = 0, b2 = 0;
          memcpy(&b1, (double*)(av1 + 1) + i, 8);
          memcpy(&b2, (double*)(av2 + 1) + i, 8);
          if (b1 != b2)
            return fprintf(stderr, "FAIL OptTest.matvec(n=%d,alias=%d)[%d]: interp=%.17g jit=%.17g\n",
                           sz, aliased, i, ((double*)(av1 + 1))[i], ((double*)(av2 + 1))[i]),
                   1;
        }
      }
    }

    // Verify BCE + two-pointer + inline newarray + ArrayList + Iterator + Random!
    auto jitBc = (intptr_t (*)(intptr_t))mBc->jitFn;
    for (int sz : {16, 200}) {
      int32_t iv = interpret(rt, *oc, *mBc, {JVal::ofInt(sz)}).i();
      int32_t jv = (int32_t)jitBc(sz);
      if (iv != jv)
        return fprintf(stderr, "FAIL OptTest.bceAndColl(%d): interp=%d jit=%d\n", sz, iv, jv), 1;
    }

    gHeap.freeAll();
  }

  // 8. Regression & optimization checks: 16B boxed layout, HashMap tombstones, cached Pattern RxProg GC,
  //    O(1) largeObjs GC, user equals/hashCode/toString via JIT, downward + field-backed BCE, flat vtable.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    // 8a. Boxed primitives <= 4B fit in 16-byte slab (value at header gap offset 4).
    for (JClass* bc : {rt.clsInteger, rt.clsFloat, rt.clsBoolean, rt.clsCharacter, rt.clsByte, rt.clsShort})
      if (bc->instSize != 16 || bc->fields.empty() || bc->fields[0].offset != 4)
        return fprintf(stderr, "FAIL boxed layout %s: size=%u off=%u\n", bc->name.c_str(), bc->instSize,
                       bc->fields.empty() ? 0u : bc->fields[0].offset),
               1;
    // Verify addBuiltinField natural alignment matches C++ J*Fields structs.
    if (rt.clsItr->fields[2].offset != sizeof(JHeader) + offsetof(JItrFields, len) ||
        rt.clsHashMap->fields[5].offset != sizeof(JHeader) + offsetof(JHashMapFields, used) ||
        rt.clsPattern->fields[2].offset != sizeof(JHeader) + offsetof(JPatternFields, prog) ||
        rt.clsMatcher->fields[5].offset != sizeof(JHeader) + offsetof(JMatcherFields, matched))
      return fprintf(stderr, "FAIL builtin field alignment mismatch\n"), 1;

    // 8b. HashMap tombstone reclamation (put/remove churn must not blindly double table).
    {
      JHeader* hm = jvmNewObjRaw(rt.clsHashMap);
      jvmHmInit(hm, 16);
      for (int i = 0; i < 200; i++) {
        void* k = jvmBoxInt(1000 + i);
        jvmHmPut(hm, k, jvmBoxInt(i));
        jvmHmRemove(hm, k);
      }
      JHashMapFields* hmf = hmBody(hm);
      if (hmf->size != 0 || !hmf->keys || hmf->keys->len > 32)
        return fprintf(stderr, "FAIL HashMap tombstone reclamation: size=%d cap=%d\n", hmf->size,
                       hmf->keys ? hmf->keys->len : 0),
               1;
    }

    // 8c. Cached RxProg on Pattern + GC sweep of unreachable patterns.
    {
      JHeader* livePat = (JHeader*)jvmPatternCompile(jvmNewString("([a-z]+)=([0-9]+)", 17), 0);
      RxProg* p0 = ((JPatternFields*)(livePat + 1))->prog;
      if (!p0)
        return fprintf(stderr, "FAIL Pattern RxProg not cached\n"), 1;
      void* m = jvmPatternMatcher(livePat, jvmNewString("a=1 b=22", 8));
      if (!jvmMatcherFind(m, -1) || !jvmMatcherFind(m, -1) || ((JPatternFields*)(livePat + 1))->prog != p0)
        return fprintf(stderr, "FAIL Pattern cached RxProg reuse\n"), 1;
      for (int i = 0; i < 8; i++)
        jvmPatternCompile(jvmNewString("[0-9]+", 6), 0);
      size_t beforeRx = gHeap.rxProgs.size();
      gHeap.collect();
      if (gHeap.rxProgs.size() >= beforeRx || ((JPatternFields*)(livePat + 1))->prog != p0)
        return fprintf(stderr, "FAIL Pattern RxProg GC sweep: before=%zu after=%zu\n", beforeRx, gHeap.rxProgs.size()), 1;
    }

    // 8d. O(1) largeObjs mark-sweep (nested large arrays).
    {
      JHeader* outer = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Object;"), 128);
      JHeader* inner = (JHeader*)jvmNewArray(10, 256);
      ((int32_t*)(inner + 1))[42] = 777;
      ((JHeader**)(outer + 1))[0] = inner;
      for (int i = 0; i < 8; i++)
        jvmNewArray(10, 256);  // unreachable large arrays
      size_t beforeLarge = gHeap.largeObjs.size();
      gHeap.collect();
      if (gHeap.largeObjs.size() >= beforeLarge || ((int32_t*)(inner + 1))[42] != 777)
        return fprintf(stderr, "FAIL largeObjs GC: before=%zu after=%zu\n", beforeLarge, gHeap.largeObjs.size()), 1;
    }

    // 8e. User equals/hashCode/toString via JIT + downward/field-backed BCE + megamorphic vtable dispatch.
    {
      // UserKey(int id) overriding equals/hashCode/toString + field-backed array BCE + downward BCE.
      ClassWriter kw("UserKey");
      uint16_t fId = kw.addMember(CP_Fieldref, "UserKey", "id", "I");
      uint16_t fData = kw.addMember(CP_Fieldref, "UserKey", "data", "[I");
      uint16_t objInit = kw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t cUserKey = kw.addClass("UserKey");
      uint16_t sPrefix = kw.addString("K#");
      uint16_t mStrValI = kw.addMember(CP_Methodref, "java/lang/String", "valueOf", "(I)Ljava/lang/String;");
      uint16_t mStrConcat = kw.addMember(CP_Methodref, "java/lang/String", "concat", "(Ljava/lang/String;)Ljava/lang/String;");
      kw.addField(0x0001, "id", "I");
      kw.addField(0x0001, "data", "[I");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, objInit);
        c.put({0x2a, 0x1b});
        c.op2(0xb5, fId);
        c.put({0xb1});
        kw.addMethod(0x0001, "<init>", "(I)V", 2, 2, std::move(c.b));
      }
      {
        // hashCode() { return this.id * 31 + 7; }
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb4, fId);
        c.put({0x10, 31, 0x68, 0x10, 7, 0x60, 0xac});
        kw.addMethod(0x0001, "hashCode", "()I", 3, 1, std::move(c.b));
      }
      {
        // equals(Object o) { return (o instanceof UserKey) && ((UserKey)o).id == this.id; }
        ByteBuf c;
        c.put({0x2b});
        c.op2(0xc1, cUserKey);
        c.put({0x99, 0x00, 0x14});  // ifeq ret0
        c.put({0x2a});
        c.op2(0xb4, fId);
        c.put({0x2b});
        c.op2(0xc0, cUserKey);
        c.op2(0xb4, fId);
        c.put({0xa0, 0x00, 0x05});  // if_icmpne ret0
        c.put({0x04, 0xac});        // iconst_1; ireturn
        c.put({0x03, 0xac});        // iconst_0; ireturn
        kw.addMethod(0x0001, "equals", "(Ljava/lang/Object;)Z", 3, 2, std::move(c.b));
      }
      {
        // toString() { return "K#".concat(String.valueOf(this.id)); }
        ByteBuf c;
        c.op2(0x13, sPrefix);
        c.put({0x2a});
        c.op2(0xb4, fId);
        c.op2(0xb8, mStrValI);
        c.op2(0xb6, mStrConcat);
        c.put({0xb0});
        kw.addMethod(0x0001, "toString", "()Ljava/lang/String;", 3, 1, std::move(c.b));
      }
      {
        // sumField() { int s = 0; for (int i = 0; i < this.data.length; i++) s += this.data[i]; return s; }
        ByteBuf c;
        c.put({0x03, 0x3c, 0x03, 0x3d});  // s=0 (loc1), i=0 (loc2)
        size_t hdr = c.b.size();
        c.put({0x1c, 0x2a});
        c.op2(0xb4, fData);
        c.put({0xbe});
        size_t jExit = c.b.size();
        c.put({0xa2, 0x00, 0x00});  // if_icmpge exit
        c.put({0x1b, 0x2a});
        c.op2(0xb4, fData);
        c.put({0x1c, 0x2e, 0x60, 0x3c});  // s += this.data[i]
        c.put({0x84, 0x02, 0x01});        // i++
        int16_t back = (int16_t)(hdr - c.b.size());
        c.put({0xa7, (uint8_t)(back >> 8), (uint8_t)back});
        int16_t fwd = (int16_t)(c.b.size() - jExit);
        c.b[jExit + 1] = (uint8_t)(fwd >> 8);
        c.b[jExit + 2] = (uint8_t)fwd;
        c.put({0x1b, 0xac});
        kw.addMethod(0x0001, "sumField", "()I", 4, 3, std::move(c.b));
      }
      {
        // static int sumDown(int[] a) { int s = 0; for (int i = a.length - 1; i >= 0; i--) s += a[i]; return s; }
        ByteBuf c;
        c.put({0x03, 0x3c, 0x2a, 0xbe, 0x04, 0x64, 0x3d});  // s=0 (loc1), i=a.length-1 (loc2)
        size_t hdr = c.b.size();
        c.put({0x1c});
        size_t jExit = c.b.size();
        c.put({0x9b, 0x00, 0x00});  // iflt exit
        c.put({0x1b, 0x2a, 0x1c, 0x2e, 0x60, 0x3c});
        c.put({0x84, 0x02, 0xff});  // i--
        int16_t back = (int16_t)(hdr - c.b.size());
        c.put({0xa7, (uint8_t)(back >> 8), (uint8_t)back});
        int16_t fwd = (int16_t)(c.b.size() - jExit);
        c.b[jExit + 1] = (uint8_t)(fwd >> 8);
        c.b[jExit + 2] = (uint8_t)fwd;
        c.put({0x1b, 0xac});
        kw.addMethod(0x0009, "sumDown", "([I)I", 4, 3, std::move(c.b));
      }
      auto kwB = kw.finish();
      if (!rt.loadBytes(kwB.data(), kwB.size()))
        return fprintf(stderr, "FAIL UserKey load\n"), 1;

      // Megamorphic virtual dispatch test (5 concrete subclasses of Shape -> exercises vtableIdx O(1) dispatch).
      auto shBaseB = buildShapeBase();
      if (!rt.loadBytes(shBaseB.data(), shBaseB.size()))
        return fprintf(stderr, "FAIL Shape base load\n"), 1;
      for (int si = 0; si < 5; si++) {
        auto sb = buildShapeSub("MegaShape" + std::to_string(si), si + 2, si + 1);
        if (!rt.loadBytes(sb.data(), sb.size()))
          return fprintf(stderr, "FAIL MegaShape%d load\n", si), 1;
      }
      ClassWriter mw("MegaCall");
      uint16_t mEval = mw.addMember(CP_Methodref, "Shape", "eval", "(I)I");
      {
        ByteBuf c;
        c.put({0x2a, 0x1b});
        c.op2(0xb6, mEval);
        c.put({0xac});
        mw.addMethod(0x0009, "call", "(LShape;I)I", 3, 2, std::move(c.b));
      }
      auto mwB = mw.finish();
      if (!rt.loadBytes(mwB.data(), mwB.size()))
        return fprintf(stderr, "FAIL MegaCall load\n"), 1;

      JvmJit jit;
      if (!jit.compile(rt, verifyIr, dumpIr))
        return 1;
      if (jit.bceLoopCount < 2)
        return fprintf(stderr, "FAIL field-backed/downward BCE: expected >=2, got %u\n", jit.bceLoopCount), 1;

      // Test JIT-dispatched equals/hashCode/toString on UserKey inside HashMap.
      JClass* kc = rt.findClass("UserKey");
      JMethod* kInit = rt.findMethod(kc, "<init>", "(I)V");
      JHeader* k1 = jvmNewObjRaw(kc);
      JHeader* k2 = jvmNewObjRaw(kc);
      invokeMethod(rt, *kc, *kInit, {JVal::ofRef(k1), JVal::ofInt(42)});
      invokeMethod(rt, *kc, *kInit, {JVal::ofRef(k2), JVal::ofInt(42)});
      JHeader* hm = jvmNewObjRaw(rt.clsHashMap);
      jvmHmInit(hm, 16);
      jvmHmPut(hm, k1, jvmBoxInt(999));
      void* got = jvmHmGet(hm, k2);
      if (!got || jvmUnboxInt(got) != 999 || objectToStdString(k1) != "K#42")
        return fprintf(stderr, "FAIL UserKey JIT equals/hashCode/toString: got=%p str=%s\n",
                       got, objectToStdString(k1).c_str()),
               1;

      // Test field-backed BCE and downward BCE.
      JHeader* arr = (JHeader*)jvmNewArray(10, 16);
      for (int i = 0; i < 16; i++)
        ((int32_t*)(arr + 1))[i] = i + 1;
      JField* df = rt.findField(kc, "data");
      memcpy((uint8_t*)k1 + df->offset, &arr, sizeof(arr));
      JMethod* mSF = rt.findMethod(kc, "sumField", "()I");
      JMethod* mSD = rt.findMethod(kc, "sumDown", "([I)I");
      int32_t sfJ = (int32_t)((intptr_t (*)(void*))mSF->jitFn)(k1);
      int32_t sdJ = (int32_t)((intptr_t (*)(void*))mSD->jitFn)(arr);
      if (sfJ != 136 || sdJ != 136)
        return fprintf(stderr, "FAIL field/down BCE: sumField=%d sumDown=%d expected=136\n", sfJ, sdJ), 1;

      // Test megamorphic O(1) vtable dispatch across all 5 subclasses.
      JClass* mc = rt.findClass("MegaCall");
      JMethod* mCall = rt.findMethod(mc, "call", "(LShape;I)I");
      auto jitCall = (intptr_t (*)(void*, intptr_t))mCall->jitFn;
      for (int si = 0; si < 5; si++) {
        JClass* sc = rt.findClass("MegaShape" + std::to_string(si));
        JHeader* obj = jvmNewObjRaw(sc);
        JMethod* sInit = rt.findMethod(sc, "<init>", "(I)V");
        invokeMethod(rt, *sc, *sInit, {JVal::ofRef(obj), JVal::ofInt(3)});
        int32_t gotV = (int32_t)jitCall(obj, 10);
        int32_t expV = 3 * (si + 2) + 10 + (si + 1);
        if (gotV != expV)
          return fprintf(stderr, "FAIL megamorphic vtable MegaShape%d: got=%d exp=%d\n", si, gotV, expV), 1;
      }
    }
    gHeap.freeAll();
  }
  return 0;
}

static int runSelfTest(bool bench, bool verifyIr, bool dumpIr) {
  JvmRuntime rt;
  initRuntimeStreams(rt);
  auto ptB = buildPointClass();
  auto shBaseB = buildShapeBase();
  auto shAB = buildShapeSub("ShapeA", 3, 1);
  auto shBB = buildShapeSub("ShapeB", 5, 2);
  auto shCB = buildShapeSub("ShapeC", 7, 3);
  auto tnB = buildTreeNodeClass();
  auto colB = buildColorEnumClass();
  auto benchB = buildBenchClass();
  if (!rt.loadBytes(ptB.data(), ptB.size()) || !rt.loadBytes(shBaseB.data(), shBaseB.size()) ||
      !rt.loadBytes(shAB.data(), shAB.size()) || !rt.loadBytes(shBB.data(), shBB.size()) ||
      !rt.loadBytes(shCB.data(), shCB.size()) || !rt.loadBytes(tnB.data(), tnB.size()) ||
      !rt.loadBytes(colB.data(), colB.size()) || !rt.loadBytes(benchB.data(), benchB.size()))
    return fprintf(stderr, "jvm: failed to parse generated .class images\n"), 1;

  JClass* bc = rt.findClass("Bench");
  JMethod *mFib = rt.findMethod(bc, "fib", "(I)I"),
          *mSieve = rt.findMethod(bc, "sieve", "(I)I"),
          *mDot = rt.findMethod(bc, "dot", "([D[DI)D"),
          *mWalk = rt.findMethod(bc, "walk", "(I)I"),
          *mArith = rt.findMethod(bc, "arithTest", "(I)I"),
          *mPoly = rt.findMethod(bc, "polyTest", "(I)I"),
          *mFeat = rt.findMethod(bc, "featureTest", "()I"),
          *mTry = rt.findMethod(bc, "tryCatchTest", "()I"),
          *mGc = rt.findMethod(bc, "gcStress", "(I)I"),
          *mR2 = rt.findMethod(bc, "round2Test", "()I");

  double t0 = vmNowMs();
  JvmJit jit;
  if (!jit.compile(rt, verifyIr, dumpIr))
    return 1;
  double compileMs = vmNowMs() - t0;

  auto jitArith = (intptr_t (*)(intptr_t))mArith->jitFn;
  for (int x : {-1000, -7, 0, 13, 12345}) {
    int32_t iv = interpret(rt, *bc, *mArith, {JVal::ofInt(x)}).i(), jv = (int32_t)jitArith(x);
    if (iv != jv)
      return fprintf(stderr, "FAIL arithTest(%d): interp=%d jit=%d\n", x, iv, jv), 1;
  }

  // Test featureTest (<clinit>, ConstantValue, StringBuilder, invokedynamic, Math, Arrays.fill, Integer.parseInt)
  {
    int32_t iv = interpret(rt, *bc, *mFeat, {}).i();
    int32_t jv = (int32_t)((intptr_t (*)())mFeat->jitFn)();
    // 100 + 8 + 1 + 456 + (9 + 3 + 5 + 11) + 1 + 12 + 5 = 611
    if (iv != 611 || jv != 611)
      return fprintf(stderr, "FAIL featureTest: interp=%d jit=%d expected=611\n", iv, jv), 1;
  }

  // Test round2Test (LambdaMetafactory, ArrayList/Iterator, HashMap, HashSet, Arrays.sort, Enum, String)
  {
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *bc, *mR2, {}).i();
    rt.jitEnabled = savedJit;
    int32_t jv = (int32_t)((intptr_t (*)())mR2->jitFn)();
    if (iv != 111 || jv != 111)
      return fprintf(stderr, "FAIL round2Test: interp=%d jit=%d expected=111\n", iv, jv), 1;
  }

  // Test try/catch + athrow + catching ArithmeticException thrown from JITted callee (BOTH interp & JIT!)
  {
    if (!mTry->jitFn)
      return fprintf(stderr, "FAIL tryCatchTest: method was not JIT-compiled!\n"), 1;
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *bc, *mTry, {}).i();
    rt.jitEnabled = savedJit;
    int32_t jv = (int32_t)((intptr_t (*)())mTry->jitFn)();
    if (iv != 42 || jv != 42)
      return fprintf(stderr, "FAIL tryCatchTest: interp=%d jit=%d expected=42\n", iv, jv), 1;
  }

  // Test System.out.printf formatting helper directly
  {
    JHeader* fmt = jvmNewString("val=%8d %.3f %s%n", 17);
    JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Object;"), 3);
    JHeader** el = (JHeader**)(arr + 1);
    el[0] = (JHeader*)jvmBoxInt(42);
    el[1] = (JHeader*)jvmBoxDouble(3.14159);
    el[2] = jvmNewString("ok", 2);
    std::string out = javaFormat(jstrData(fmt), (size_t)fmt->len, arr);
    if (out != "val=      42 3.142 ok\n")
      return fprintf(stderr, "FAIL javaFormat: got='%s'\n", out.c_str()), 1;
  }

  const int dotN = 65536;
  void *arrA = jvmNewArray(7, dotN), *arrB = jvmNewArray(7, dotN);
  double *da = (double*)((JHeader*)arrA + 1), *db = (double*)((JHeader*)arrB + 1);
  for (int i = 0; i < dotN; i++) {
    da[i] = (double)((i & 7) - 3) * 0.25;
    db[i] = (double)(((i * 3) & 7) - 2) * 0.5;
  }

  printf("rivr JVM (.class loader + interpreter + GC + RIR JIT; compile=%.2f ms, verify-ir=%s)\n", compileMs, verifyIr ? "on" : "off");
  printf("%-24s %14s %11s %11s %10s\n", "Benchmark", "Result", "Interp(ms)", "JIT(ms)", "Speedup");
  printf("--------------------------------------------------------------------------\n");

  auto runI = [&](const char* label, JMethod* m, int n, int reps, int32_t expect) -> bool {
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    double ti0 = vmNowMs();
    int32_t iv = interpret(rt, *bc, *m, {JVal::ofInt(n)}).i();
    double ti = vmNowMs() - ti0;
    rt.jitEnabled = savedJit;
    auto fn = (intptr_t (*)(intptr_t))m->jitFn;
    int32_t jv = 0;
    double tj0 = vmNowMs();
    for (int r = 0; r < reps; r++)
      jv = (int32_t)fn(n);
    double tj = (vmNowMs() - tj0) / reps;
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
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    double ti0 = vmNowMs();
    double iv = interpret(rt, *bc, *mDot, {JVal::ofRef(arrA), JVal::ofRef(arrB), JVal::ofInt(dotN)}).d();
    double ti = vmNowMs() - ti0;
    rt.jitEnabled = savedJit;
    auto fn = (double (*)(void*, void*, intptr_t))mDot->jitFn;
    int reps = bench ? 500 : 1;
    double jv = 0, tj0 = vmNowMs();
    for (int r = 0; r < reps; r++)
      jv = fn(arrA, arrB, dotN);
    double tj = (vmNowMs() - tj0) / reps;
    if (iv != jv)
      return fprintf(stderr, "FAIL dot(65536): interp=%.17g jit=%.17g\n", iv, jv), 1;
    printf("%-24s %14.3f %11.3f %11.3f %9.1fx\n", "dot(double[65536])", jv, ti, tj, ti / (tj > 1e-6 ? tj : 1e-6));
  }
  if (!runI("Point.walk(200000)", mWalk, 200000, bench ? 50 : 1, -1))
    return 1;
  if (!runI("Shape.poly(200000)", mPoly, 200000, bench ? 50 : 1, -1))
    return 1;
  if (!runI(bench ? "TreeNode.gc(800)" : "TreeNode.gc(400)", mGc, bench ? 800 : 400, 1, -1))
    return 1;

  printf("ALL TESTS PASSED (interpreter == RIR JIT; gcRuns=%zu, slabs=%zu)\n", gHeap.gcRuns, gHeap.slabs.size());
  gHeap.freeAll();
  if (!bench) {
    if (runCoreFeatureTests(verifyIr, dumpIr) != 0)
      return 1;
    printf("CORE FEATURE TESTS PASSED (JAR/DEFLATE, threads/sync/wait-notify, reflection/LineNumberTable, java.io, collections/BigInteger/regex, JIT try/catch)\n");
  }
  return 0;
}
