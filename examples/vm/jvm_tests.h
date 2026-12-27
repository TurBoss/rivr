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
  struct RawAnnoPair {
    uint16_t nameIdx;
    uint8_t tag;
    uint16_t valIdx;
  };
  struct RawAnno {
    uint16_t typeIdx;
    std::vector<RawAnnoPair> pairs;
  };
  struct RawM {
    uint16_t fl, n, d, ms, ml;
    std::vector<uint8_t> code;
    std::vector<RawEx> ex;
    std::vector<JLineNum> lines;
    std::vector<RawAnno> annos;
  };
  struct RawBm {
    uint16_t mh;
    std::vector<uint16_t> args;
  };
  std::vector<RawCp> cp;
  uint16_t accessFlags = 0x0021;
  uint16_t thisCls, superCls, codeName, constValName = 0, bsmName = 0, srcFileAttr = 0, srcFileIdx = 0, lntAttr = 0, rvaAttr = 0;
  std::vector<uint16_t> ifaces;
  std::vector<RawF> fields;
  std::vector<RawM> methods;
  std::vector<RawBm> bsms;
  std::vector<RawAnno> clsAnnos;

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
  uint16_t addLong(int64_t v) {
    cp.push_back({CP_Long, 0, 0, (uint64_t)v, ""});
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
  void addClassAnno(std::string_view typeDesc, std::vector<RawAnnoPair> pairs = {}) {
    if (!rvaAttr)
      rvaAttr = addUtf8("RuntimeVisibleAnnotations");
    clsAnnos.push_back({addUtf8(typeDesc), std::move(pairs)});
  }
  void addMethodAnno(size_t mIdx, std::string_view typeDesc, std::vector<RawAnnoPair> pairs = {}) {
    if (!rvaAttr)
      rvaAttr = addUtf8("RuntimeVisibleAnnotations");
    methods[mIdx].annos.push_back({addUtf8(typeDesc), std::move(pairs)});
  }
  __attribute__((noinline)) void addMethod(uint16_t fl, std::string_view n, std::string_view d, uint16_t ms, uint16_t ml,
                                           std::vector<uint8_t> c, std::vector<RawEx> ex = {}, std::vector<JLineNum> lines = {}) {
    if (!lines.empty() && !lntAttr)
      lntAttr = addUtf8("LineNumberTable");
    methods.push_back({fl, addUtf8(n), addUtf8(d), ms, ml, std::move(c), std::move(ex), std::move(lines), {}});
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
    auto emitRva = [&](const std::vector<RawAnno>& anns) {
      o.u2(rvaAttr);
      uint32_t alen = 2;
      for (const RawAnno& a : anns)
        alen += 4 + (uint32_t)a.pairs.size() * 5;
      o.u4(alen);
      o.u2((uint16_t)anns.size());
      for (const RawAnno& a : anns) {
        o.u2(a.typeIdx);
        o.u2((uint16_t)a.pairs.size());
        for (const RawAnnoPair& p : a.pairs) {
          o.u2(p.nameIdx);
          o.u1(p.tag);
          o.u2(p.valIdx);
        }
      }
    };
    o.u2((uint16_t)methods.size());
    for (const RawM& m : methods) {
      o.u2(m.fl);
      o.u2(m.n);
      o.u2(m.d);
      uint16_t nmAttr = (uint16_t)((!m.code.empty() ? 1 : 0) + (!m.annos.empty() ? 1 : 0));
      o.u2(nmAttr);
      if (!m.code.empty()) {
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
      if (!m.annos.empty())
        emitRva(m.annos);
    }
    uint16_t nClsAttr = (uint16_t)((!bsms.empty() ? 1 : 0) + (srcFileAttr ? 1 : 0) + (!clsAnnos.empty() ? 1 : 0));
    o.u2(nClsAttr);
    if (srcFileAttr) {
      o.u2(srcFileAttr);
      o.u4(2);
      o.u2(srcFileIdx);
    }
    if (!clsAnnos.empty())
      emitRva(clsAnnos);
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

__attribute__((noinline, cold)) static int runCoreFeatureTests(bool verifyIr, bool dumpIr = false) {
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
    rt.resolveClass("java/io/FileWriter");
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
    rt.resolveClass("java/util/PriorityQueue");
    rt.resolveClass("java/math/BigInteger");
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
    rt.resolveClass("java/util/regex/Pattern");
    if (rt.clsItr->fields[2].offset != sizeof(JHeader) + offsetof(JItrFields, len) ||
        rt.clsHashMap->fields[4].offset != sizeof(JHeader) + offsetof(JHashMapFields, used) ||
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

__attribute__((noinline, cold)) static int runModernJavaFeatureTests(bool verifyIr, bool dumpIr) {
  auto runInterpAndJit = [&](JvmRuntime& rt, JClass* cls, const char* mn, const char* md, int32_t expected) -> bool {
    JMethod* m = rt.findMethod(cls, mn, md);
    if (!m || !m->jitFn)
      return fprintf(stderr, "FAIL %s.%s not JIT-compiled\n", cls->name.c_str(), mn), false;
    bool saved = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *cls, *m, {}).i();
    rt.jitEnabled = saved;
    int32_t jv = (int32_t)((intptr_t (*)())m->jitFn)();
    if (iv != expected || jv != expected)
      return fprintf(stderr, "FAIL %s.%s: interp=%d jit=%d expected=%d\n", cls->name.c_str(), mn, iv, jv, expected), false;
    return true;
  };

  // M1. Streams, Primitive Streams, Collectors & Java 8/9 Collection Ops (interp + JIT)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("StreamTest");
    uint16_t mLmf = cw.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                 "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;"
                                 "Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)"
                                 "Ljava/lang/invoke/CallSite;");
    uint16_t mhLmf = cw.addMethodHandle(6, mLmf);
    auto mkLam = [&](const char* iface, const char* sam, const char* samD, const char* implNm, const char* implD) {
      uint16_t mhImpl = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "StreamTest", implNm, implD));
      uint16_t bsm = cw.addBootstrapMethod(mhLmf, {cw.addMethodType(samD), mhImpl, cw.addMethodType(implD)});
      return cw.addInvokeDynamic(bsm, sam, std::string("()L") + iface + ";");
    };
    uint16_t idEven = mkLam("java/util/function/Predicate", "test", "(Ljava/lang/Object;)Z", "isEven", "(Ljava/lang/Integer;)Z");
    uint16_t idMul3 = mkLam("java/util/function/Function", "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", "mul3", "(Ljava/lang/Integer;)Ljava/lang/Integer;");
    uint16_t idMod2 = mkLam("java/util/function/Function", "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", "mod2", "(Ljava/lang/Integer;)Ljava/lang/Integer;");
    uint16_t idInc = mkLam("java/util/function/UnaryOperator", "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", "inc", "(Ljava/lang/Integer;)Ljava/lang/Integer;");
    uint16_t idSum2 = mkLam("java/util/function/BinaryOperator", "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;", "sum2", "(Ljava/lang/Integer;Ljava/lang/Integer;)Ljava/lang/Integer;");
    uint16_t idToI = mkLam("java/util/function/ToIntFunction", "applyAsInt", "(Ljava/lang/Object;)I", "unboxI", "(Ljava/lang/Integer;)I");
    uint16_t idSqI = mkLam("java/util/function/IntUnaryOperator", "applyAsInt", "(I)I", "sqInt", "(I)I");
    uint16_t idGt2 = mkLam("java/util/function/IntPredicate", "test", "(I)Z", "gt2", "(I)Z");
    uint16_t idFlat = mkLam("java/util/function/Function", "apply", "(Ljava/lang/Object;)Ljava/lang/Object;", "dupStream", "(Ljava/lang/Integer;)Ljava/util/stream/Stream;");
    uint16_t idSup7 = mkLam("java/util/function/Supplier", "get", "()Ljava/lang/Object;", "sup7", "()Ljava/lang/Integer;");
    uint16_t idBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t idUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t idUnboxL = cw.addMember(CP_Methodref, "java/lang/Long", "longValue", "()J");
    uint16_t mListOf4 = cw.addMember(CP_InterfaceMethodref, "java/util/List", "of",
                                     "(Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;)Ljava/util/List;");
    uint16_t mSetOf3 = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "of",
                                    "(Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;)Ljava/util/Set;");
    uint16_t mMapOf2 = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "of",
                                    "(Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;)Ljava/util/Map;");
    uint16_t mMapEntry = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "entry", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/util/Map$Entry;");
    uint16_t mMapOfEnt = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "ofEntries", "([Ljava/util/Map$Entry;)Ljava/util/Map;");
    uint16_t mCollStream = cw.addMember(CP_InterfaceMethodref, "java/util/List", "stream", "()Ljava/util/stream/Stream;");
    uint16_t mStFilter = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "filter", "(Ljava/util/function/Predicate;)Ljava/util/stream/Stream;");
    uint16_t mStMap = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "map", "(Ljava/util/function/Function;)Ljava/util/stream/Stream;");
    uint16_t mStFlat = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "flatMap", "(Ljava/util/function/Function;)Ljava/util/stream/Stream;");
    uint16_t mStDist = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "distinct", "()Ljava/util/stream/Stream;");
    uint16_t mStSort = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "sorted", "()Ljava/util/stream/Stream;");
    uint16_t mStSkip = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "skip", "(J)Ljava/util/stream/Stream;");
    uint16_t mStLim = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "limit", "(J)Ljava/util/stream/Stream;");
    uint16_t mStCollect = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "collect", "(Ljava/util/stream/Collector;)Ljava/lang/Object;");
    uint16_t mStReduce = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "reduce", "(Ljava/lang/Object;Ljava/util/function/BinaryOperator;)Ljava/lang/Object;");
    uint16_t mStCount = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "count", "()J");
    uint16_t mStAny = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "anyMatch", "(Ljava/util/function/Predicate;)Z");
    uint16_t mStAll = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "allMatch", "(Ljava/util/function/Predicate;)Z");
    uint16_t mStNone = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "noneMatch", "(Ljava/util/function/Predicate;)Z");
    uint16_t mStIter = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "iterate", "(Ljava/lang/Object;Ljava/util/function/UnaryOperator;)Ljava/util/stream/Stream;");
    uint16_t mStGen = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "generate", "(Ljava/util/function/Supplier;)Ljava/util/stream/Stream;");
    uint16_t mStOf1 = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "of", "(Ljava/lang/Object;)Ljava/util/stream/Stream;");
    uint16_t mStConcat = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "concat", "(Ljava/util/stream/Stream;Ljava/util/stream/Stream;)Ljava/util/stream/Stream;");
    uint16_t mStToList = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "toList", "()Ljava/util/List;");
    uint16_t mColJoin3 = cw.addMember(CP_Methodref, "java/util/stream/Collectors", "joining", "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Ljava/util/stream/Collector;");
    uint16_t mColGroup2 = cw.addMember(CP_Methodref, "java/util/stream/Collectors", "groupingBy", "(Ljava/util/function/Function;Ljava/util/stream/Collector;)Ljava/util/stream/Collector;");
    uint16_t mColPart = cw.addMember(CP_Methodref, "java/util/stream/Collectors", "partitioningBy", "(Ljava/util/function/Predicate;)Ljava/util/stream/Collector;");
    uint16_t mColCnt = cw.addMember(CP_Methodref, "java/util/stream/Collectors", "counting", "()Ljava/util/stream/Collector;");
    uint16_t mColSumI = cw.addMember(CP_Methodref, "java/util/stream/Collectors", "summingInt", "(Ljava/util/function/ToIntFunction;)Ljava/util/stream/Collector;");
    uint16_t mIsRangeC = cw.addMember(CP_InterfaceMethodref, "java/util/stream/IntStream", "rangeClosed", "(II)Ljava/util/stream/IntStream;");
    uint16_t mIsFilter = cw.addMember(CP_InterfaceMethodref, "java/util/stream/IntStream", "filter", "(Ljava/util/function/IntPredicate;)Ljava/util/stream/IntStream;");
    uint16_t mIsMap = cw.addMember(CP_InterfaceMethodref, "java/util/stream/IntStream", "map", "(Ljava/util/function/IntUnaryOperator;)Ljava/util/stream/IntStream;");
    uint16_t mIsStats = cw.addMember(CP_InterfaceMethodref, "java/util/stream/IntStream", "summaryStatistics", "()Ljava/util/IntSummaryStatistics;");
    uint16_t mStatsSum = cw.addMember(CP_Methodref, "java/util/IntSummaryStatistics", "getSum", "()J");
    uint16_t mStatsMax = cw.addMember(CP_Methodref, "java/util/IntSummaryStatistics", "getMax", "()I");
    uint16_t mArrStreamD = cw.addMember(CP_Methodref, "java/util/Arrays", "stream", "([D)Ljava/util/stream/DoubleStream;");
    uint16_t mDsAvg = cw.addMember(CP_InterfaceMethodref, "java/util/stream/DoubleStream", "average", "()Ljava/util/OptionalDouble;");
    uint16_t mOdGet = cw.addMember(CP_Methodref, "java/util/OptionalDouble", "getAsDouble", "()D");
    uint16_t mHmC = cw.addClass("java/util/HashMap");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t mMapCia = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "computeIfAbsent", "(Ljava/lang/Object;Ljava/util/function/Function;)Ljava/lang/Object;");
    uint16_t mMapMerge = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "merge", "(Ljava/lang/Object;Ljava/lang/Object;Ljava/util/function/BiFunction;)Ljava/lang/Object;");
    uint16_t mMapGet = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mMapSize = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "size", "()I");
    uint16_t mListSize = cw.addMember(CP_InterfaceMethodref, "java/util/List", "size", "()I");
    uint16_t mSetSize = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "size", "()I");
    uint16_t mAlC = cw.addClass("java/util/ArrayList");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mAlRemIf = cw.addMember(CP_InterfaceMethodref, "java/util/Collection", "removeIf", "(Ljava/util/function/Predicate;)Z");
    uint16_t mAlRepAll = cw.addMember(CP_InterfaceMethodref, "java/util/List", "replaceAll", "(Ljava/util/function/UnaryOperator;)V");
    uint16_t mAlGet = cw.addMember(CP_Methodref, "java/util/ArrayList", "get", "(I)Ljava/lang/Object;");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t cEntry = cw.addClass("java/util/Map$Entry");
    uint16_t sCom = cw.addString(","), sLb = cw.addString("["), sRb = cw.addString("]");
    uint16_t sExpectJoin = cw.addString("[6,12]");
    uint16_t sK1 = cw.addString("a"), sK2 = cw.addString("b");

    // Static lambda target helpers
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, idUnboxI);
      c.put({0x05, 0x70, 0x9a, 0x00, 0x05, 0x04, 0xac, 0x03, 0xac});
      cw.addMethod(0x0009, "isEven", "(Ljava/lang/Integer;)Z", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, idUnboxI);
      c.put({0x06, 0x68});
      c.op2(0xb8, idBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "mul3", "(Ljava/lang/Integer;)Ljava/lang/Integer;", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, idUnboxI);
      c.put({0x05, 0x70});
      c.op2(0xb8, idBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "mod2", "(Ljava/lang/Integer;)Ljava/lang/Integer;", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, idUnboxI);
      c.put({0x04, 0x60});
      c.op2(0xb8, idBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "inc", "(Ljava/lang/Integer;)Ljava/lang/Integer;", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, idUnboxI);
      c.put({0x2b});
      c.op2(0xb6, idUnboxI);
      c.put({0x60});
      c.op2(0xb8, idBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "sum2", "(Ljava/lang/Integer;Ljava/lang/Integer;)Ljava/lang/Integer;", 3, 2, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, idUnboxI);
      c.put({0xac});
      cw.addMethod(0x0009, "unboxI", "(Ljava/lang/Integer;)I", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x1a, 0x1a, 0x68, 0xac});
      cw.addMethod(0x0009, "sqInt", "(I)I", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x1a, 0x05, 0xa4, 0x00, 0x05, 0x04, 0xac, 0x03, 0xac});
      cw.addMethod(0x0009, "gt2", "(I)Z", 2, 1, std::move(c.b));
    }
    {
      // dupStream(x) -> Stream.concat(Stream.of(x), Stream.of(x))
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb8, mStOf1);
      c.put({0x2a});
      c.op2(0xb8, mStOf1);
      c.op2(0xb8, mStConcat);
      c.put({0xb0});
      cw.addMethod(0x0009, "dupStream", "(Ljava/lang/Integer;)Ljava/util/stream/Stream;", 3, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x10, 7});
      c.op2(0xb8, idBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "sup7", "()Ljava/lang/Integer;", 2, 0, std::move(c.b));
    }
    {
      // static int run(): exercises streams, collectors, primitive streams, List.of/Set.of/Map.of/computeIfAbsent/merge/removeIf/replaceAll
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0 (loc0)
      // 1) List.of(4, 2, 3, 2) -> stream -> filter(even) -> distinct -> sorted -> map(*3) -> joining(",","[","]") == "[6,12]" (+10)
      for (int v : {4, 2, 3, 2}) {
        c.put({(uint8_t)(0x03 + v)});
        c.op2(0xb8, idBoxI);
      }
      c.op2(0xb8, mListOf4);
      c.put({0x4c});  // loc1 = list
      c.put({0x2b});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStFilter);
      c.put({0x02, 0x00});
      c.op2(0xb9, mStDist);
      c.put({0x01, 0x00});
      c.op2(0xb9, mStSort);
      c.put({0x01, 0x00});
      c.op2(0xba, idMul3);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStMap);
      c.put({0x02, 0x00});
      c.op2(0x13, sCom);
      c.op2(0x13, sLb);
      c.op2(0x13, sRb);
      c.op2(0xb8, mColJoin3);
      c.op2(0xb9, mStCollect);
      c.put({0x02, 0x00});
      c.op2(0x13, sExpectJoin);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});  // acc += 10

      // 2) groupingBy(mod2, counting()): even count = 3 -> acc += 3
      c.put({0x2b});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idMod2);
      c.put({0x00, 0x00});
      c.op2(0xb8, mColCnt);
      c.op2(0xb8, mColGroup2);
      c.op2(0xb9, mStCollect);
      c.put({0x02, 0x00});
      c.put({0x03});
      c.op2(0xb8, idBoxI);
      c.op2(0xb9, mMapGet);
      c.put({0x02, 0x00});
      c.op2(0xb6, idUnboxL);
      c.put({0x88, 0x1a, 0x60, 0x3b});  // acc += 3 (total 13)

      // 3) partitioningBy(even): map size == 2, summingInt on list = 4+2+3+2 = 11 -> acc += 13 (total 26)
      c.put({0x2b});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb8, mColPart);
      c.op2(0xb9, mStCollect);
      c.put({0x02, 0x00});
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idToI);
      c.put({0x00, 0x00});
      c.op2(0xb8, mColSumI);
      c.op2(0xb9, mStCollect);
      c.put({0x02, 0x00});
      c.op2(0xb6, idUnboxI);
      c.put({0x1a, 0x60, 0x3b});

      // 4) Infinite Stream.iterate(1, inc).skip(2).limit(4).reduce(0, sum2) = 3+4+5+6 = 18 -> total 44
      c.put({0x04});
      c.op2(0xb8, idBoxI);
      c.op2(0xba, idInc);
      c.put({0x00, 0x00});
      c.op2(0xb8, mStIter);
      c.put({0x05, 0x85});
      c.op2(0xb9, mStSkip);
      c.put({0x03, 0x00});
      c.put({0x07, 0x85});
      c.op2(0xb9, mStLim);
      c.put({0x03, 0x00});
      c.put({0x03});
      c.op2(0xb8, idBoxI);
      c.op2(0xba, idSum2);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStReduce);
      c.put({0x03, 0x00});
      c.op2(0xb6, idUnboxI);
      c.put({0x1a, 0x60, 0x3b});

      // 5) Infinite Stream.generate(sup7).limit(3).flatMap(dupStream).count() = 6 -> total 50
      c.op2(0xba, idSup7);
      c.put({0x00, 0x00});
      c.op2(0xb8, mStGen);
      c.put({0x06, 0x85});
      c.op2(0xb9, mStLim);
      c.put({0x03, 0x00});
      c.op2(0xba, idFlat);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStFlat);
      c.put({0x02, 0x00});
      c.op2(0xb9, mStCount);
      c.put({0x01, 0x00, 0x88, 0x1a, 0x60, 0x3b});

      // 6) IntStream.rangeClosed(1, 5).filter(x > 2).map(x*x).summaryStatistics() -> sum=9+16+25=50, max=25 -> acc += 75 (total 125)
      c.put({0x04, 0x08});
      c.op2(0xb8, mIsRangeC);
      c.op2(0xba, idGt2);
      c.put({0x00, 0x00});
      c.op2(0xb9, mIsFilter);
      c.put({0x02, 0x00});
      c.op2(0xba, idSqI);
      c.put({0x00, 0x00});
      c.op2(0xb9, mIsMap);
      c.put({0x02, 0x00});
      c.op2(0xb9, mIsStats);
      c.put({0x01, 0x00, 0x59});
      c.op2(0xb6, mStatsSum);
      c.put({0x88, 0x1a, 0x60, 0x3b});
      c.op2(0xb6, mStatsMax);
      c.put({0x1a, 0x60, 0x3b});

      // 7) Arrays.stream(new double[]{2.0, 4.0, 6.0}).average().getAsDouble() == 4.0 -> acc += 4 (total 129)
      c.put({0x06, 0xbc, 7, 0x59, 0x03, 0x05, 0x87, 0x52, 0x59, 0x04, 0x07, 0x87, 0x52, 0x59, 0x05, 0x10, 6, 0x87, 0x52});
      c.op2(0xb8, mArrStreamD);
      c.op2(0xb9, mDsAvg);
      c.put({0x01, 0x00});
      c.op2(0xb6, mOdGet);
      c.put({0x8e, 0x1a, 0x60, 0x3b});

      // 8) Set.of, Map.of, Map.ofEntries, computeIfAbsent, merge, removeIf, replaceAll, anyMatch/allMatch/noneMatch/toList
      c.put({0x04});
      c.op2(0xb8, idBoxI);
      c.put({0x05});
      c.op2(0xb8, idBoxI);
      c.put({0x06});
      c.op2(0xb8, idBoxI);
      c.op2(0xb8, mSetOf3);
      c.op2(0xb9, mSetSize);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});  // +3 -> 132

      c.op2(0x13, sK1);
      c.put({0x04});
      c.op2(0xb8, idBoxI);
      c.op2(0x13, sK2);
      c.put({0x05});
      c.op2(0xb8, idBoxI);
      c.op2(0xb8, mMapOf2);
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});  // +2 -> 134

      c.put({0x04});
      c.op2(0xbd, cEntry);
      c.put({0x59, 0x03});
      c.op2(0x13, sK1);
      c.put({0x10, 9});
      c.op2(0xb8, idBoxI);
      c.op2(0xb8, mMapEntry);
      c.put({0x53});
      c.op2(0xb8, mMapOfEnt);
      c.op2(0x13, sK1);
      c.op2(0xb9, mMapGet);
      c.put({0x02, 0x00});
      c.op2(0xb6, idUnboxI);
      c.put({0x1a, 0x60, 0x3b});  // +9 -> 143

      // HashMap computeIfAbsent + merge
      c.op2(0xbb, mHmC);
      c.put({0x59});
      c.op2(0xb7, mHmInit);
      c.put({0x59, 0x05});
      c.op2(0xb8, idBoxI);
      c.op2(0xba, idMul3);
      c.put({0x00, 0x00});
      c.op2(0xb9, mMapCia);
      c.put({0x03, 0x00, 0x57});  // hm[2] = 6
      c.put({0x05});
      c.op2(0xb8, idBoxI);
      c.put({0x07});
      c.op2(0xb8, idBoxI);
      c.op2(0xba, idSum2);
      c.put({0x00, 0x00});
      c.op2(0xb9, mMapMerge);
      c.put({0x04, 0x00});
      c.op2(0xb6, idUnboxI);
      c.put({0x1a, 0x60, 0x3b});  // 6 + 4 = +10 -> 153

      // ArrayList removeIf(isEven) + replaceAll(inc) on [1, 2, 3, 4] -> [1, 3] -> [2, 4] -> get(1) = 4 (+4 -> 157)
      c.op2(0xbb, mAlC);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x4d});  // loc2 = al
      for (int v : {1, 2, 3, 4}) {
        c.put({0x2c, (uint8_t)(0x03 + v)});
        c.op2(0xb8, idBoxI);
        c.op2(0xb6, mAlAdd);
        c.put({0x57});
      }
      c.put({0x2c});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb9, mAlRemIf);
      c.put({0x02, 0x00, 0x57});
      c.put({0x2c});
      c.op2(0xba, idInc);
      c.put({0x00, 0x00});
      c.op2(0xb9, mAlRepAll);
      c.put({0x02, 0x00});
      c.put({0x2c, 0x04});
      c.op2(0xb6, mAlGet);
      c.op2(0xb6, idUnboxI);
      c.put({0x1a, 0x60, 0x3b});  // +4 -> 157

      // anyMatch/allMatch/noneMatch/toList on [2, 4] -> all even (1+1+0+2 = +4 -> 161)
      c.put({0x2c});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStAny);
      c.put({0x02, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStAll);
      c.put({0x02, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb9, mStNone);
      c.put({0x02, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb9, mCollStream);
      c.put({0x01, 0x00});
      c.op2(0xb9, mStToList);
      c.put({0x01, 0x00});
      c.op2(0xb9, mListSize);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 12, 4, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL StreamTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("StreamTest"), "run", "()I", 161))
      return 1;
    gHeap.freeAll();
  }

  // M2. java.util.concurrent: Atomics, ReentrantLock+Condition, CountDownLatch, Semaphore,
  //     ConcurrentHashMap, BlockingQueue, ExecutorService+Future, CompletableFuture (interp + JIT)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("ConcTest");
    uint16_t mLmf = cw.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                 "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;"
                                 "Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)"
                                 "Ljava/lang/invoke/CallSite;");
    uint16_t mhLmf = cw.addMethodHandle(6, mLmf);
    uint16_t mhWork = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "ConcTest", "worker",
                                                         "(Ljava/util/concurrent/atomic/AtomicInteger;Ljava/util/concurrent/locks/ReentrantLock;"
                                                         "Ljava/util/concurrent/CountDownLatch;Ljava/util/concurrent/ConcurrentHashMap;"
                                                         "Ljava/util/concurrent/ArrayBlockingQueue;I)V"));
    uint16_t bsmWork = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("()V"), mhWork, cw.addMethodType("()V")});
    uint16_t idWork = cw.addInvokeDynamic(bsmWork, "run",
                                          "(Ljava/util/concurrent/atomic/AtomicInteger;Ljava/util/concurrent/locks/ReentrantLock;"
                                          "Ljava/util/concurrent/CountDownLatch;Ljava/util/concurrent/ConcurrentHashMap;"
                                          "Ljava/util/concurrent/ArrayBlockingQueue;I)Ljava/lang/Runnable;");
    uint16_t mhCall = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "ConcTest", "callTask", "()Ljava/lang/Integer;"));
    uint16_t bsmCall = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("()Ljava/lang/Object;"), mhCall, cw.addMethodType("()Ljava/lang/Integer;")});
    uint16_t idCall = cw.addInvokeDynamic(bsmCall, "call", "()Ljava/util/concurrent/Callable;");
    uint16_t mhSup = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "ConcTest", "callTask", "()Ljava/lang/Integer;"));
    uint16_t bsmSup = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("()Ljava/lang/Object;"), mhSup, cw.addMethodType("()Ljava/lang/Integer;")});
    uint16_t idSup = cw.addInvokeDynamic(bsmSup, "get", "()Ljava/util/function/Supplier;");
    uint16_t mhAdd10 = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "ConcTest", "add10", "(Ljava/lang/Integer;)Ljava/lang/Integer;"));
    uint16_t bsmAdd10 = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("(Ljava/lang/Object;)Ljava/lang/Object;"), mhAdd10, cw.addMethodType("(Ljava/lang/Integer;)Ljava/lang/Integer;")});
    uint16_t idAdd10 = cw.addInvokeDynamic(bsmAdd10, "apply", "()Ljava/util/function/Function;");
    uint16_t mhComb = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "ConcTest", "addPair", "(Ljava/lang/Integer;Ljava/lang/Integer;)Ljava/lang/Integer;"));
    uint16_t bsmComb = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;"), mhComb, cw.addMethodType("(Ljava/lang/Integer;Ljava/lang/Integer;)Ljava/lang/Integer;")});
    uint16_t idComb = cw.addInvokeDynamic(bsmComb, "apply", "()Ljava/util/function/BiFunction;");

    uint16_t cAi = cw.addClass("java/util/concurrent/atomic/AtomicInteger");
    uint16_t mAiInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "<init>", "(I)V");
    uint16_t mAiInc = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "incrementAndGet", "()I");
    uint16_t mAiCas = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "compareAndSet", "(II)Z");
    uint16_t mAiGet = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "get", "()I");
    uint16_t cRl = cw.addClass("java/util/concurrent/locks/ReentrantLock");
    uint16_t mRlInit = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "<init>", "()V");
    uint16_t mRlLock = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "lock", "()V");
    uint16_t mRlUnlock = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "unlock", "()V");
    uint16_t mRlHeld = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "isHeldByCurrentThread", "()Z");
    uint16_t cCdl = cw.addClass("java/util/concurrent/CountDownLatch");
    uint16_t mCdlInit = cw.addMember(CP_Methodref, "java/util/concurrent/CountDownLatch", "<init>", "(I)V");
    uint16_t mCdlDown = cw.addMember(CP_Methodref, "java/util/concurrent/CountDownLatch", "countDown", "()V");
    uint16_t mCdlAwait = cw.addMember(CP_Methodref, "java/util/concurrent/CountDownLatch", "await", "()V");
    uint16_t cSem = cw.addClass("java/util/concurrent/Semaphore");
    uint16_t mSemInit = cw.addMember(CP_Methodref, "java/util/concurrent/Semaphore", "<init>", "(I)V");
    uint16_t mSemTry = cw.addMember(CP_Methodref, "java/util/concurrent/Semaphore", "tryAcquire", "()Z");
    uint16_t mSemRel = cw.addMember(CP_Methodref, "java/util/concurrent/Semaphore", "release", "()V");
    uint16_t mSemAvail = cw.addMember(CP_Methodref, "java/util/concurrent/Semaphore", "availablePermits", "()I");
    uint16_t cChm = cw.addClass("java/util/concurrent/ConcurrentHashMap");
    uint16_t mChmInit = cw.addMember(CP_Methodref, "java/util/concurrent/ConcurrentHashMap", "<init>", "()V");
    uint16_t mChmPut = cw.addMember(CP_Methodref, "java/util/concurrent/ConcurrentHashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mChmSize = cw.addMember(CP_Methodref, "java/util/concurrent/ConcurrentHashMap", "size", "()I");
    uint16_t cAbq = cw.addClass("java/util/concurrent/ArrayBlockingQueue");
    uint16_t mAbqInit = cw.addMember(CP_Methodref, "java/util/concurrent/ArrayBlockingQueue", "<init>", "(I)V");
    uint16_t mAbqPut = cw.addMember(CP_Methodref, "java/util/concurrent/ArrayBlockingQueue", "put", "(Ljava/lang/Object;)V");
    uint16_t mAbqTake = cw.addMember(CP_Methodref, "java/util/concurrent/ArrayBlockingQueue", "take", "()Ljava/lang/Object;");
    uint16_t mExPool = cw.addMember(CP_Methodref, "java/util/concurrent/Executors", "newFixedThreadPool", "(I)Ljava/util/concurrent/ExecutorService;");
    uint16_t mExExec = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/ExecutorService", "execute", "(Ljava/lang/Runnable;)V");
    uint16_t mExSub = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/ExecutorService", "submit", "(Ljava/util/concurrent/Callable;)Ljava/util/concurrent/Future;");
    uint16_t mExShut = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/ExecutorService", "shutdown", "()V");
    uint16_t mExAwait = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/ExecutorService", "awaitTermination", "(JLjava/util/concurrent/TimeUnit;)Z");
    uint16_t fTuSec = cw.addMember(CP_Fieldref, "java/util/concurrent/TimeUnit", "SECONDS", "Ljava/util/concurrent/TimeUnit;");
    uint16_t mFutGet = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/Future", "get", "()Ljava/lang/Object;");
    uint16_t mCfComp = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "completedFuture", "(Ljava/lang/Object;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfSup = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "supplyAsync", "(Ljava/util/function/Supplier;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfApply = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "thenApply", "(Ljava/util/function/Function;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfComb = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "thenCombine", "(Ljava/util/concurrent/CompletionStage;Ljava/util/function/BiFunction;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfJoin = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "join", "()Ljava/lang/Object;");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");

    {
      // worker(ai, lock, latch, chm, bq, id): lock, ai.inc x 50, unlock, chm.put(id, id), bq.put(id), latch.countDown
      ByteBuf c;
      c.put({0x2b});
      c.op2(0xb6, mRlLock);
      c.put({0x03, 0x36, 6});  // i = 0
      size_t lp = c.b.size();
      c.put({0x15, 6, 0x10, 50});
      size_t br = c.br(0xa2);
      c.put({0x2a});
      c.op2(0xb6, mAiInc);
      c.put({0x57, 0x84, 6, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(br, c.b.size());
      c.put({0x2b});
      c.op2(0xb6, mRlUnlock);
      c.put({0x19, 3, 0x15, 5});
      c.op2(0xb8, mBoxI);
      c.put({0x59});
      c.op2(0xb6, mChmPut);
      c.put({0x57});
      c.put({0x19, 4, 0x15, 5});
      c.op2(0xb8, mBoxI);
      c.op2(0xb6, mAbqPut);
      c.put({0x2c});
      c.op2(0xb6, mCdlDown);
      c.put({0xb1});
      cw.addMethod(0x0009, "worker",
                   "(Ljava/util/concurrent/atomic/AtomicInteger;Ljava/util/concurrent/locks/ReentrantLock;"
                   "Ljava/util/concurrent/CountDownLatch;Ljava/util/concurrent/ConcurrentHashMap;"
                   "Ljava/util/concurrent/ArrayBlockingQueue;I)V",
                   6, 7, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x10, 21});
      c.op2(0xb8, mBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "callTask", "()Ljava/lang/Integer;", 2, 0, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mUnboxI);
      c.put({0x10, 10, 0x60});
      c.op2(0xb8, mBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "add10", "(Ljava/lang/Integer;)Ljava/lang/Integer;", 3, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mUnboxI);
      c.put({0x2b});
      c.op2(0xb6, mUnboxI);
      c.put({0x60});
      c.op2(0xb8, mBoxI);
      c.put({0xb0});
      cw.addMethod(0x0009, "addPair", "(Ljava/lang/Integer;Ljava/lang/Integer;)Ljava/lang/Integer;", 3, 2, std::move(c.b));
    }
    {
      ByteBuf c;
      c.op2(0xbb, cAi);
      c.put({0x59, 0x03});
      c.op2(0xb7, mAiInit);
      c.put({0x4b});  // loc0 = ai
      c.op2(0xbb, cRl);
      c.put({0x59});
      c.op2(0xb7, mRlInit);
      c.put({0x4c});  // loc1 = lock
      c.op2(0xbb, cCdl);
      c.put({0x59, 0x07});
      c.op2(0xb7, mCdlInit);
      c.put({0x4d});  // loc2 = latch(4)
      c.op2(0xbb, cChm);
      c.put({0x59});
      c.op2(0xb7, mChmInit);
      c.put({0x4e});  // loc3 = chm
      c.op2(0xbb, cAbq);
      c.put({0x59, 0x10, 8});
      c.op2(0xb7, mAbqInit);
      c.put({0x3a, 4});  // loc4 = bq
      c.put({0x05});
      c.op2(0xb8, mExPool);
      c.put({0x3a, 5});  // loc5 = pool(2)
      for (int id = 1; id <= 4; id++) {
        c.put({0x19, 5, 0x2a, 0x2b, 0x2c, 0x2d, 0x19, 4, (uint8_t)(0x03 + id)});
        c.op2(0xba, idWork);
        c.put({0x00, 0x00});
        c.op2(0xb9, mExExec);
        c.put({0x02, 0x00});
      }
      c.put({0x2c});
      c.op2(0xb6, mCdlAwait);  // wait for all 4 workers: ai=200, chm.size=4, bq has 1+2+3+4=10
      c.put({0x19, 5});
      c.op2(0xba, idCall);
      c.put({0x00, 0x00});
      c.op2(0xb9, mExSub);
      c.put({0x02, 0x00});
      c.op2(0xb9, mFutGet);
      c.put({0x01, 0x00});
      c.op2(0xb6, mUnboxI);
      c.put({0x36, 6});  // loc6 = 21
      c.put({0x19, 5});
      c.op2(0xb9, mExShut);
      c.put({0x01, 0x00});
      c.put({0x19, 5, 0x10, 5, 0x85});
      c.op2(0xb2, fTuSec);
      c.op2(0xb9, mExAwait);
      c.put({0x04, 0x00, 0x57});
      // Drain bq (4 items summing to 10)
      for (int k = 0; k < 4; k++) {
        c.put({0x15, 6, 0x19, 4});
        c.op2(0xb6, mAbqTake);
        c.op2(0xb6, mUnboxI);
        c.put({0x60, 0x36, 6});
      }
      // Semaphore(1): tryAcquire -> 1, tryAcquire -> 0, release, availablePermits -> 1 (+2)
      c.op2(0xbb, cSem);
      c.put({0x59, 0x04});
      c.op2(0xb7, mSemInit);
      c.put({0x59});
      c.op2(0xb6, mSemTry);
      c.put({0x15, 6, 0x60, 0x36, 6, 0x59});
      c.op2(0xb6, mSemTry);
      c.put({0x15, 6, 0x60, 0x36, 6, 0x59});
      c.op2(0xb6, mSemRel);
      c.op2(0xb6, mSemAvail);
      c.put({0x15, 6, 0x60, 0x36, 6});
      // ReentrantLock isHeldByCurrentThread + AtomicInteger.compareAndSet(200, 205)
      c.put({0x2b});
      c.op2(0xb6, mRlLock);
      c.put({0x2b});
      c.op2(0xb6, mRlHeld);
      c.put({0x15, 6, 0x60, 0x36, 6, 0x2b});
      c.op2(0xb6, mRlUnlock);
      c.put({0x2a, 0x11, 0x00, 200, 0x11, 0x00, 205});
      c.op2(0xb6, mAiCas);
      c.put({0x15, 6, 0x60, 0x36, 6});
      // CompletableFuture.supplyAsync(21).thenApply(+10).thenCombine(completedFuture(5), +) = 36
      c.op2(0xba, idSup);
      c.put({0x00, 0x00});
      c.op2(0xb8, mCfSup);
      c.op2(0xba, idAdd10);
      c.put({0x00, 0x00});
      c.op2(0xb6, mCfApply);
      c.put({0x08});
      c.op2(0xb8, mBoxI);
      c.op2(0xb8, mCfComp);
      c.op2(0xba, idComb);
      c.put({0x00, 0x00});
      c.op2(0xb6, mCfComb);
      c.op2(0xb6, mCfJoin);
      c.op2(0xb6, mUnboxI);
      c.put({0x15, 6, 0x60, 0x36, 6});
      // Total: ai.get()(205) + chm.size()(4) + loc6(21+10+2+1+1+36=71) = 280
      c.put({0x2a});
      c.op2(0xb6, mAiGet);
      c.put({0x2d});
      c.op2(0xb6, mChmSize);
      c.put({0x60, 0x15, 6, 0x60, 0xac});
      cw.addMethod(0x0009, "run", "()I", 12, 8, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL ConcTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("ConcTest"), "run", "()I", 280))
      return 1;
    gHeap.freeAll();
  }

  // M3. java.nio.file, ByteBuffer, StandardCharsets & java.time (interp + JIT)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("NioTimeTest");
    uint16_t sDir = cw.addString("tmp/jvm_nio_test");
    uint16_t sSub = cw.addString("sub/../hello.txt");
    uint16_t sText = cw.addString("line1\nline2");
    uint16_t sDate = cw.addString("2024-01-31");
    uint16_t sPat = cw.addString("yyyy/MM/dd HH:mm");
    uint16_t sExpFmt = cw.addString("2024/02/29 14:30");
    uint16_t mPathOf = cw.addMember(CP_InterfaceMethodref, "java/nio/file/Path", "of", "(Ljava/lang/String;[Ljava/lang/String;)Ljava/nio/file/Path;");
    uint16_t mPathRes = cw.addMember(CP_InterfaceMethodref, "java/nio/file/Path", "resolve", "(Ljava/lang/String;)Ljava/nio/file/Path;");
    uint16_t mPathNorm = cw.addMember(CP_InterfaceMethodref, "java/nio/file/Path", "normalize", "()Ljava/nio/file/Path;");
    uint16_t mPathPar = cw.addMember(CP_InterfaceMethodref, "java/nio/file/Path", "getParent", "()Ljava/nio/file/Path;");
    uint16_t mFilesMk = cw.addMember(CP_Methodref, "java/nio/file/Files", "createDirectories", "(Ljava/nio/file/Path;[Ljava/nio/file/attribute/FileAttribute;)Ljava/nio/file/Path;");
    uint16_t mFilesWs = cw.addMember(CP_Methodref, "java/nio/file/Files", "writeString", "(Ljava/nio/file/Path;Ljava/lang/CharSequence;[Ljava/nio/file/OpenOption;)Ljava/nio/file/Path;");
    uint16_t mFilesRs = cw.addMember(CP_Methodref, "java/nio/file/Files", "readString", "(Ljava/nio/file/Path;)Ljava/lang/String;");
    uint16_t mFilesLines = cw.addMember(CP_Methodref, "java/nio/file/Files", "readAllLines", "(Ljava/nio/file/Path;)Ljava/util/List;");
    uint16_t mFilesSize = cw.addMember(CP_Methodref, "java/nio/file/Files", "size", "(Ljava/nio/file/Path;)J");
    uint16_t mFilesList = cw.addMember(CP_Methodref, "java/nio/file/Files", "list", "(Ljava/nio/file/Path;)Ljava/util/stream/Stream;");
    uint16_t mFilesDel = cw.addMember(CP_Methodref, "java/nio/file/Files", "deleteIfExists", "(Ljava/nio/file/Path;)Z");
    uint16_t mStCount = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "count", "()J");
    uint16_t mListSize = cw.addMember(CP_InterfaceMethodref, "java/util/List", "size", "()I");
    uint16_t mBbAlloc = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "allocate", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbOrder = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "order", "(Ljava/nio/ByteOrder;)Ljava/nio/ByteBuffer;");
    uint16_t fLe = cw.addMember(CP_Fieldref, "java/nio/ByteOrder", "LITTLE_ENDIAN", "Ljava/nio/ByteOrder;");
    uint16_t mBbPutI = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putInt", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbPutD = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putDouble", "(D)Ljava/nio/ByteBuffer;");
    uint16_t mBbFlip = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "flip", "()Ljava/nio/ByteBuffer;");
    uint16_t mBbGetI = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getInt", "()I");
    uint16_t mBbGetD = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getDouble", "()D");
    uint16_t mBbRem = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "remaining", "()I");
    uint16_t fUtf8 = cw.addMember(CP_Fieldref, "java/nio/charset/StandardCharsets", "UTF_8", "Ljava/nio/charset/Charset;");
    uint16_t cStr = cw.addClass("java/lang/String");
    uint16_t mStrInitBC = cw.addMember(CP_Methodref, "java/lang/String", "<init>", "([BLjava/nio/charset/Charset;)V");
    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "(Ljava/nio/charset/Charset;)[B");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mLdParse = cw.addMember(CP_Methodref, "java/time/LocalDate", "parse", "(Ljava/lang/CharSequence;)Ljava/time/LocalDate;");
    uint16_t mLdPlusM = cw.addMember(CP_Methodref, "java/time/LocalDate", "plusMonths", "(J)Ljava/time/LocalDate;");
    uint16_t mLdLeap = cw.addMember(CP_Methodref, "java/time/LocalDate", "isLeapYear", "()Z");
    uint16_t mLdAtT = cw.addMember(CP_Methodref, "java/time/LocalDate", "atTime", "(II)Ljava/time/LocalDateTime;");
    uint16_t mDtfPat = cw.addMember(CP_Methodref, "java/time/format/DateTimeFormatter", "ofPattern", "(Ljava/lang/String;)Ljava/time/format/DateTimeFormatter;");
    uint16_t mLdtFmt = cw.addMember(CP_Methodref, "java/time/LocalDateTime", "format", "(Ljava/time/format/DateTimeFormatter;)Ljava/lang/String;");
    uint16_t mLdtParse2 = cw.addMember(CP_Methodref, "java/time/LocalDateTime", "parse", "(Ljava/lang/CharSequence;Ljava/time/format/DateTimeFormatter;)Ljava/time/LocalDateTime;");
    uint16_t mLdtHour = cw.addMember(CP_Methodref, "java/time/LocalDateTime", "getHour", "()I");
    uint16_t mInstSec = cw.addMember(CP_Methodref, "java/time/Instant", "ofEpochSecond", "(J)Ljava/time/Instant;");
    uint16_t mInstPlus = cw.addMember(CP_Methodref, "java/time/Instant", "plusSeconds", "(J)Ljava/time/Instant;");
    uint16_t mDurBet = cw.addMember(CP_Methodref, "java/time/Duration", "between", "(Ljava/time/temporal/Temporal;Ljava/time/temporal/Temporal;)Ljava/time/Duration;");
    uint16_t mDurSec = cw.addMember(CP_Methodref, "java/time/Duration", "toSeconds", "()J");
    uint16_t mPerBet = cw.addMember(CP_Methodref, "java/time/Period", "between", "(Ljava/time/LocalDate;Ljava/time/LocalDate;)Ljava/time/Period;");
    uint16_t mPerDays = cw.addMember(CP_Methodref, "java/time/Period", "getDays", "()I");
    uint16_t cStrArr = cw.addClass("java/lang/String");
    uint16_t cFa = cw.addClass("java/nio/file/attribute/FileAttribute");
    uint16_t cOo = cw.addClass("java/nio/file/OpenOption");
    uint16_t dVal = cw.addDouble(12.5);

    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0 (loc0)
      // Path.of("tmp/jvm_nio_test").resolve("sub/../hello.txt").normalize()
      c.op2(0x13, sDir);
      c.put({0x03});
      c.op2(0xbd, cStrArr);
      c.op2(0xb8, mPathOf);
      c.put({0x4c});  // loc1 = dir
      c.put({0x2b});
      c.op2(0x13, sSub);
      c.op2(0xb9, mPathRes);
      c.put({0x02, 0x00});
      c.op2(0xb9, mPathNorm);
      c.put({0x01, 0x00, 0x4d});  // loc2 = file
      c.put({0x2c});
      c.op2(0xb9, mPathPar);
      c.put({0x01, 0x00, 0x03});
      c.op2(0xbd, cFa);
      c.op2(0xb8, mFilesMk);
      c.put({0x57});
      c.put({0x2c});
      c.op2(0x13, sText);
      c.put({0x03});
      c.op2(0xbd, cOo);
      c.op2(0xb8, mFilesWs);
      c.put({0x57});
      // readString == sText (+10), readAllLines.size == 2 (+2), size == 11 (+11), list.count == 1 (+1)
      c.put({0x2c});
      c.op2(0xb8, mFilesRs);
      c.op2(0x13, sText);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb8, mFilesLines);
      c.op2(0xb9, mListSize);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb8, mFilesSize);
      c.put({0x88, 0x1a, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb8, mFilesList);
      c.op2(0xb9, mStCount);
      c.put({0x01, 0x00, 0x88, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb8, mFilesDel);
      c.put({0x57, 0x2b});
      c.op2(0xb8, mFilesDel);
      c.put({0x57});  // acc = 24

      // ByteBuffer LITTLE_ENDIAN putInt(100) + putDouble(12.5) + flip -> getInt + (int)getDouble + remaining(0) = +112 -> 136
      c.put({0x10, 16});
      c.op2(0xb8, mBbAlloc);
      c.op2(0xb2, fLe);
      c.op2(0xb6, mBbOrder);
      c.put({0x10, 100});
      c.op2(0xb6, mBbPutI);
      c.op2(0x14, dVal);
      c.op2(0xb6, mBbPutD);
      c.op2(0xb6, mBbFlip);
      c.put({0x59});
      c.op2(0xb6, mBbGetI);
      c.put({0x1a, 0x60, 0x3b, 0x59});
      c.op2(0xb6, mBbGetD);
      c.put({0x8e, 0x1a, 0x60, 0x3b});
      c.op2(0xb6, mBbRem);
      c.put({0x1a, 0x60, 0x3b});

      // StandardCharsets.UTF_8 round-trip new String(sText.getBytes(UTF_8), UTF_8).equals(sText) (+5 -> 141)
      c.op2(0xbb, cStr);
      c.put({0x59});
      c.op2(0x13, sText);
      c.op2(0xb2, fUtf8);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb2, fUtf8);
      c.op2(0xb7, mStrInitBC);
      c.op2(0x13, sText);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});

      // java.time: LocalDate.parse("2024-01-31").plusMonths(1) -> 2024-02-29 (leap=1), atTime(14,30) formatted & parsed back (hour=14)
      c.op2(0x13, sDate);
      c.op2(0xb8, mLdParse);
      c.put({0x4e});  // loc3 = 2024-01-31
      c.put({0x2d, 0x04, 0x85});
      c.op2(0xb6, mLdPlusM);
      c.put({0x3a, 4});  // loc4 = 2024-02-29
      c.put({0x19, 4});
      c.op2(0xb6, mLdLeap);
      c.put({0x1a, 0x60, 0x3b});  // +1 -> 142
      c.op2(0x13, sPat);
      c.op2(0xb8, mDtfPat);
      c.put({0x3a, 5});  // loc5 = fmt
      c.put({0x19, 4, 0x10, 14, 0x10, 30});
      c.op2(0xb6, mLdAtT);
      c.put({0x19, 5});
      c.op2(0xb6, mLdtFmt);
      c.put({0x59});
      c.op2(0x13, sExpFmt);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});  // +10 -> 152
      c.put({0x19, 5});
      c.op2(0xb8, mLdtParse2);
      c.op2(0xb6, mLdtHour);
      c.put({0x1a, 0x60, 0x3b});  // +14 -> 166
      // Duration.between(Instant(1000), Instant(1000).plusSeconds(45)).toSeconds() == 45 -> 211
      c.put({0x11, 0x03, 0xe8, 0x85});
      c.op2(0xb8, mInstSec);
      c.put({0x59, 0x10, 45, 0x85});
      c.op2(0xb6, mInstPlus);
      c.op2(0xb8, mDurBet);
      c.op2(0xb6, mDurSec);
      c.put({0x88, 0x1a, 0x60, 0x3b});
      // Period.between(2024-01-31, 2024-02-29).getDays() == 29 -> 240
      c.put({0x2d, 0x19, 4});
      c.op2(0xb8, mPerBet);
      c.op2(0xb6, mPerDays);
      c.put({0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 6, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL NioTimeTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("NioTimeTest"), "run", "()I", 240))
      return 1;
    gHeap.freeAll();
  }

  // M4. BigDecimal, LinkedHashMap, TreeSet, BitSet, Base64, Scanner, CRC32/Adler32/GZIP (interp + JIT)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("StdlibTest");
    uint16_t cBd = cw.addClass("java/math/BigDecimal");
    uint16_t mBdInit = cw.addMember(CP_Methodref, "java/math/BigDecimal", "<init>", "(Ljava/lang/String;)V");
    uint16_t mBdDiv = cw.addMember(CP_Methodref, "java/math/BigDecimal", "divide", "(Ljava/math/BigDecimal;ILjava/math/RoundingMode;)Ljava/math/BigDecimal;");
    uint16_t mBdStr = cw.addMember(CP_Methodref, "java/math/BigDecimal", "toPlainString", "()Ljava/lang/String;");
    uint16_t fRmHu = cw.addMember(CP_Fieldref, "java/math/RoundingMode", "HALF_UP", "Ljava/math/RoundingMode;");
    uint16_t cLhm = cw.addClass("java/util/LinkedHashMap");
    uint16_t mLhmInit = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "<init>", "()V");
    uint16_t mLhmPut = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mLhmKeys = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "keySet", "()Ljava/util/Set;");
    uint16_t mItr = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "iterator", "()Ljava/util/Iterator;");
    uint16_t mItrNext = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t cTs = cw.addClass("java/util/TreeSet");
    uint16_t mTsInit = cw.addMember(CP_Methodref, "java/util/TreeSet", "<init>", "()V");
    uint16_t mTsAdd = cw.addMember(CP_Methodref, "java/util/TreeSet", "add", "(Ljava/lang/Object;)Z");
    uint16_t mTsFirst = cw.addMember(CP_Methodref, "java/util/TreeSet", "first", "()Ljava/lang/Object;");
    uint16_t cBs = cw.addClass("java/util/BitSet");
    uint16_t mBsInit = cw.addMember(CP_Methodref, "java/util/BitSet", "<init>", "()V");
    uint16_t mBsSet = cw.addMember(CP_Methodref, "java/util/BitSet", "set", "(I)V");
    uint16_t mBsCard = cw.addMember(CP_Methodref, "java/util/BitSet", "cardinality", "()I");
    uint16_t mB64Enc = cw.addMember(CP_Methodref, "java/util/Base64", "getEncoder", "()Ljava/util/Base64$Encoder;");
    uint16_t mB64Dec = cw.addMember(CP_Methodref, "java/util/Base64", "getDecoder", "()Ljava/util/Base64$Decoder;");
    uint16_t mEncStr = cw.addMember(CP_Methodref, "java/util/Base64$Encoder", "encodeToString", "([B)Ljava/lang/String;");
    uint16_t mDecStr = cw.addMember(CP_Methodref, "java/util/Base64$Decoder", "decode", "(Ljava/lang/String;)[B");
    uint16_t cSc = cw.addClass("java/util/Scanner");
    uint16_t mScInit = cw.addMember(CP_Methodref, "java/util/Scanner", "<init>", "(Ljava/lang/String;)V");
    uint16_t mScDelim = cw.addMember(CP_Methodref, "java/util/Scanner", "useDelimiter", "(Ljava/lang/String;)Ljava/util/Scanner;");
    uint16_t mScNextI = cw.addMember(CP_Methodref, "java/util/Scanner", "nextInt", "()I");
    uint16_t cCrc = cw.addClass("java/util/zip/CRC32");
    uint16_t mCrcInit = cw.addMember(CP_Methodref, "java/util/zip/CRC32", "<init>", "()V");
    uint16_t mCrcUpd = cw.addMember(CP_Methodref, "java/util/zip/CRC32", "update", "([B)V");
    uint16_t mCrcVal = cw.addMember(CP_Methodref, "java/util/zip/CRC32", "getValue", "()J");
    uint16_t cBaos = cw.addClass("java/io/ByteArrayOutputStream");
    uint16_t mBaosInit = cw.addMember(CP_Methodref, "java/io/ByteArrayOutputStream", "<init>", "()V");
    uint16_t mBaosArr = cw.addMember(CP_Methodref, "java/io/ByteArrayOutputStream", "toByteArray", "()[B");
    uint16_t cBais = cw.addClass("java/io/ByteArrayInputStream");
    uint16_t mBaisInit = cw.addMember(CP_Methodref, "java/io/ByteArrayInputStream", "<init>", "([B)V");
    uint16_t cGzo = cw.addClass("java/util/zip/GZIPOutputStream");
    uint16_t mGzoInit = cw.addMember(CP_Methodref, "java/util/zip/GZIPOutputStream", "<init>", "(Ljava/io/OutputStream;)V");
    uint16_t mGzoW = cw.addMember(CP_Methodref, "java/util/zip/GZIPOutputStream", "write", "([B)V");
    uint16_t mGzoCl = cw.addMember(CP_Methodref, "java/util/zip/GZIPOutputStream", "close", "()V");
    uint16_t cGzi = cw.addClass("java/util/zip/GZIPInputStream");
    uint16_t mGziInit = cw.addMember(CP_Methodref, "java/util/zip/GZIPInputStream", "<init>", "(Ljava/io/InputStream;)V");
    uint16_t mGziRead = cw.addMember(CP_Methodref, "java/util/zip/GZIPInputStream", "read", "([B)I");
    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "()[B");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t sBd1 = cw.addString("10.00"), sBd2 = cw.addString("3"), sBdExp = cw.addString("3.33");
    uint16_t sCsv = cw.addString("10,20,30"), sCom = cw.addString(",");
    uint16_t s123 = cw.addString("123456789");
    uint16_t sGzTxt = cw.addString("hello rivr gzip hello rivr gzip hello rivr gzip!");
    uint16_t sB64Exp = cw.addString("MTIzNDU2Nzg5");

    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      // 1) BigDecimal("10.00").divide(BigDecimal("3"), 2, HALF_UP).toPlainString() == "3.33" (+20)
      c.op2(0xbb, cBd);
      c.put({0x59});
      c.op2(0x13, sBd1);
      c.op2(0xb7, mBdInit);
      c.op2(0xbb, cBd);
      c.put({0x59});
      c.op2(0x13, sBd2);
      c.op2(0xb7, mBdInit);
      c.put({0x05});
      c.op2(0xb2, fRmHu);
      c.op2(0xb6, mBdDiv);
      c.op2(0xb6, mBdStr);
      c.op2(0x13, sBdExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 20, 0x68, 0x1a, 0x60, 0x3b});

      // 2) LinkedHashMap preserves insertion order (30, 10, 20) -> first key == 30 (+30 -> 50)
      c.op2(0xbb, cLhm);
      c.put({0x59});
      c.op2(0xb7, mLhmInit);
      for (int v : {30, 10, 20}) {
        c.put({0x59, 0x10, (uint8_t)v});
        c.op2(0xb8, mBoxI);
        c.put({0x59});
        c.op2(0xb6, mLhmPut);
        c.put({0x57});
      }
      c.op2(0xb6, mLhmKeys);
      c.op2(0xb9, mItr);
      c.put({0x01, 0x00});
      c.op2(0xb9, mItrNext);
      c.put({0x01, 0x00});
      c.op2(0xb6, mUnboxI);
      c.put({0x1a, 0x60, 0x3b});

      // 3) TreeSet sorted order (30, 10, 20) -> first == 10 (+10 -> 60)
      c.op2(0xbb, cTs);
      c.put({0x59});
      c.op2(0xb7, mTsInit);
      for (int v : {30, 10, 20}) {
        c.put({0x59, 0x10, (uint8_t)v});
        c.op2(0xb8, mBoxI);
        c.op2(0xb6, mTsAdd);
        c.put({0x57});
      }
      c.op2(0xb6, mTsFirst);
      c.op2(0xb6, mUnboxI);
      c.put({0x1a, 0x60, 0x3b});

      // 4) BitSet set(1), set(65), set(130) -> cardinality == 3 (+3 -> 63)
      c.op2(0xbb, cBs);
      c.put({0x59});
      c.op2(0xb7, mBsInit);
      for (int bit : {1, 65, 130}) {
        c.put({0x59, 0x11, (uint8_t)(bit >> 8), (uint8_t)bit});
        c.op2(0xb6, mBsSet);
      }
      c.op2(0xb6, mBsCard);
      c.put({0x1a, 0x60, 0x3b});

      // 5) Base64 encode("123456789") == "MTIzNDU2Nzg5" (+10) & decode length == 9 (+9 -> 82)
      c.op2(0xb8, mB64Enc);
      c.op2(0x13, s123);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mEncStr);
      c.put({0x59});
      c.op2(0x13, sB64Exp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.op2(0xb8, mB64Dec);
      c.put({0x5f});
      c.op2(0xb6, mDecStr);
      c.put({0xbe, 0x1a, 0x60, 0x3b});

      // 6) Scanner("10,20,30").useDelimiter(",") -> 10+20+30 = 60 (+60 -> 142)
      c.op2(0xbb, cSc);
      c.put({0x59});
      c.op2(0x13, sCsv);
      c.op2(0xb7, mScInit);
      c.op2(0x13, sCom);
      c.op2(0xb6, mScDelim);
      for (int k = 0; k < 3; k++) {
        c.put({0x59});
        c.op2(0xb6, mScNextI);
        c.put({0x1a, 0x60, 0x3b});
      }
      c.put({0x57});

      // 7) CRC32("123456789") == 0xCBF43926L (+15 -> 157)
      c.op2(0xbb, cCrc);
      c.put({0x59});
      c.op2(0xb7, mCrcInit);
      c.put({0x59});
      c.op2(0x13, s123);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mCrcUpd);
      c.op2(0xb6, mCrcVal);
      c.put({0x88});  // (int)0xCBF43926
      uint16_t kCrc = cw.addInt((int32_t)0xCBF43926u);
      c.op2(0x13, kCrc);
      c.put({0xa0, 0x00, 0x08, 0x1a, 0x10, 15, 0x60, 0x3b});

      // 8) GZIPOutputStream -> GZIPInputStream round-trip (48 bytes -> compressed < 48 -> decompressed == 48) (+48 -> 205)
      c.op2(0xbb, cBaos);
      c.put({0x59});
      c.op2(0xb7, mBaosInit);
      c.put({0x4c});  // loc1 = baos
      c.op2(0xbb, cGzo);
      c.put({0x59, 0x2b});
      c.op2(0xb7, mGzoInit);
      c.put({0x59});
      c.op2(0x13, sGzTxt);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mGzoW);
      c.op2(0xb6, mGzoCl);
      c.op2(0xbb, cGzi);
      c.put({0x59});
      c.op2(0xbb, cBais);
      c.put({0x59, 0x2b});
      c.op2(0xb6, mBaosArr);
      c.op2(0xb7, mBaisInit);
      c.op2(0xb7, mGziInit);
      c.put({0x10, 64, 0xbc, 8});
      c.op2(0xb6, mGziRead);
      c.put({0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL StdlibTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("StdlibTest"), "run", "()I", 205))
      return 1;
    gHeap.freeAll();
  }

  // M5. Modern Java 11–21 Language Features:
  //     Record (ObjectMethods.bootstrap), SwitchBootstraps.typeSwitch, Interface default methods
  //     (more-specific sub-interface + Iface.super.m()), String Java 11-15, Throwable suppressed,
  //     RuntimeVisibleAnnotations (interp + JIT)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);

    // Interface hierarchy with default methods: IfaceA.val()=10, IfaceB extends IfaceA overrides val()=25
    {
      ClassWriter ia("IfaceA", "java/lang/Object", 0x0601);
      ByteBuf c;
      c.put({0x10, 10, 0xac});
      ia.addMethod(0x0001, "val", "()I", 2, 1, std::move(c.b));
      auto b = ia.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return 1;
    }
    {
      ClassWriter ib("IfaceB", "java/lang/Object", 0x0601);
      ib.addInterface("IfaceA");
      ByteBuf c;
      c.put({0x10, 25, 0xac});
      ib.addMethod(0x0001, "val", "()I", 2, 1, std::move(c.b));
      auto b = ib.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return 1;
    }
    {
      // ImplSub implements IfaceA, IfaceB (inherits IfaceB.val()=25, plus superVal() calls IfaceA.super.val()=10 via invokespecial)
      ClassWriter im("ImplSub");
      im.addInterface("IfaceA");
      im.addInterface("IfaceB");
      uint16_t oi = im.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t mIaVal = im.addMember(CP_InterfaceMethodref, "IfaceA", "val", "()I");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, oi);
        c.put({0xb1});
        im.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mIaVal);
        c.put({0xac});
        im.addMethod(0x0001, "superVal", "()I", 2, 1, std::move(c.b));
      }
      auto b = im.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return 1;
    }
    // Java 16 record RecPt(int x, String tag) with ObjectMethods.bootstrap for equals/hashCode/toString
    {
      ClassWriter rw("RecPt", "java/lang/Record", 0x0031);
      rw.addField(0x0012, "x", "I");
      rw.addField(0x0012, "tag", "Ljava/lang/String;");
      uint16_t fX = rw.addMember(CP_Fieldref, "RecPt", "x", "I");
      uint16_t fTag = rw.addMember(CP_Fieldref, "RecPt", "tag", "Ljava/lang/String;");
      uint16_t rInit = rw.addMember(CP_Methodref, "java/lang/Record", "<init>", "()V");
      uint16_t mBsm = rw.addMember(CP_Methodref, "java/lang/runtime/ObjectMethods", "bootstrap",
                                   "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/TypeDescriptor;"
                                   "Ljava/lang/Class;Ljava/lang/String;[Ljava/lang/invoke/MethodHandle;)Ljava/lang/Object;");
      uint16_t mhBsm = rw.addMethodHandle(6, mBsm);
      uint16_t mhX = rw.addMethodHandle(1, fX);
      uint16_t mhTag = rw.addMethodHandle(1, fTag);
      uint16_t bsmIdx = rw.addBootstrapMethod(mhBsm, {rw.thisCls, rw.addString("x;tag"), mhX, mhTag});
      uint16_t idEq = rw.addInvokeDynamic(bsmIdx, "equals", "(LRecPt;Ljava/lang/Object;)Z");
      uint16_t idHc = rw.addInvokeDynamic(bsmIdx, "hashCode", "(LRecPt;)I");
      uint16_t idTs = rw.addInvokeDynamic(bsmIdx, "toString", "(LRecPt;)Ljava/lang/String;");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, rInit);
        c.put({0x2a, 0x1b});
        c.op2(0xb5, fX);
        c.put({0x2a, 0x2c});
        c.op2(0xb5, fTag);
        c.put({0xb1});
        rw.addMethod(0x0001, "<init>", "(ILjava/lang/String;)V", 3, 3, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a, 0x2b});
        c.op2(0xba, idEq);
        c.put({0x00, 0x00, 0xac});
        rw.addMethod(0x0001, "equals", "(Ljava/lang/Object;)Z", 3, 2, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xba, idHc);
        c.put({0x00, 0x00, 0xac});
        rw.addMethod(0x0001, "hashCode", "()I", 2, 1, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xba, idTs);
        c.put({0x00, 0x00, 0xb0});
        rw.addMethod(0x0001, "toString", "()Ljava/lang/String;", 2, 1, std::move(c.b));
      }
      auto b = rw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return 1;
    }
    // Annotation interface MyTag { String value(); int rank(); }
    {
      ClassWriter aw("MyTag", "java/lang/Object", 0x2601);
      aw.addInterface("java/lang/annotation/Annotation");
      auto b = aw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return 1;
    }
    // Annotated + SwitchBootstraps + String11 + Suppressed driver class
    {
      ClassWriter cw("ModernTest");
      uint16_t uVal = cw.addUtf8("value"), uRank = cw.addUtf8("rank"), uOk = cw.addUtf8("ok");
      uint16_t iSeven = cw.addInt(7);
      cw.addClassAnno("LMyTag;", {{uVal, 's', uOk}, {uRank, 'I', iSeven}});

      uint16_t mTsBsm = cw.addMember(CP_Methodref, "java/lang/runtime/SwitchBootstraps", "typeSwitch",
                                     "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;[Ljava/lang/Object;)"
                                     "Ljava/lang/invoke/CallSite;");
      uint16_t mhTsBsm = cw.addMethodHandle(6, mTsBsm);
      uint16_t bsmSw = cw.addBootstrapMethod(mhTsBsm, {cw.addClass("java/lang/String"), cw.addClass("java/lang/Integer"), cw.addClass("RecPt")});
      uint16_t idSw = cw.addInvokeDynamic(bsmSw, "typeSwitch", "(Ljava/lang/Object;I)I");

      uint16_t cRec = cw.addClass("RecPt");
      uint16_t mRecInit = cw.addMember(CP_Methodref, "RecPt", "<init>", "(ILjava/lang/String;)V");
      uint16_t mRecEq = cw.addMember(CP_Methodref, "RecPt", "equals", "(Ljava/lang/Object;)Z");
      uint16_t mRecHc = cw.addMember(CP_Methodref, "RecPt", "hashCode", "()I");
      uint16_t mRecTs = cw.addMember(CP_Methodref, "RecPt", "toString", "()Ljava/lang/String;");
      uint16_t cImpl = cw.addClass("ImplSub");
      uint16_t mImplInit = cw.addMember(CP_Methodref, "ImplSub", "<init>", "()V");
      uint16_t mIaVal = cw.addMember(CP_InterfaceMethodref, "IfaceA", "val", "()I");
      uint16_t mSuperVal = cw.addMember(CP_Methodref, "ImplSub", "superVal", "()I");
      uint16_t mStrStrip = cw.addMember(CP_Methodref, "java/lang/String", "strip", "()Ljava/lang/String;");
      uint16_t mStrBlank = cw.addMember(CP_Methodref, "java/lang/String", "isBlank", "()Z");
      uint16_t mStrRep = cw.addMember(CP_Methodref, "java/lang/String", "repeat", "(I)Ljava/lang/String;");
      uint16_t mStrLines = cw.addMember(CP_Methodref, "java/lang/String", "lines", "()Ljava/util/stream/Stream;");
      uint16_t mStCnt = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "count", "()J");
      uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
      uint16_t cRe = cw.addClass("java/lang/RuntimeException");
      uint16_t mReInit = cw.addMember(CP_Methodref, "java/lang/RuntimeException", "<init>", "(Ljava/lang/String;)V");
      uint16_t mAddSup = cw.addMember(CP_Methodref, "java/lang/Throwable", "addSuppressed", "(Ljava/lang/Throwable;)V");
      uint16_t mGetSup = cw.addMember(CP_Methodref, "java/lang/Throwable", "getSuppressed", "()[Ljava/lang/Throwable;");
      uint16_t cMyTag = cw.addClass("MyTag");
      uint16_t mClsIsAnno = cw.addMember(CP_Methodref, "java/lang/Class", "isAnnotationPresent", "(Ljava/lang/Class;)Z");
      uint16_t mClsGetAnno = cw.addMember(CP_Methodref, "java/lang/Class", "getAnnotation", "(Ljava/lang/Class;)Ljava/lang/annotation/Annotation;");
      uint16_t mTagRank = cw.addMember(CP_InterfaceMethodref, "MyTag", "rank", "()I");
      uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
      uint16_t sHi = cw.addString("hi"), sRecExp = cw.addString("RecPt[x=7, tag=hi]");
      uint16_t sSp = cw.addString("  ab \t"), sAb3 = cw.addString("ababab"), sBlank = cw.addString(" \t\n ");
      uint16_t sMulti = cw.addString("a\nb\r\nc");

      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      // 1) Record equals, hashCode, toString
      c.op2(0xbb, cRec);
      c.put({0x59, 0x10, 7});
      c.op2(0x13, sHi);
      c.op2(0xb7, mRecInit);
      c.put({0x4c});  // loc1 = p1
      c.op2(0xbb, cRec);
      c.put({0x59, 0x10, 7});
      c.op2(0x13, sHi);
      c.op2(0xb7, mRecInit);
      c.put({0x4d});  // loc2 = p2
      c.put({0x2b, 0x2c});
      c.op2(0xb6, mRecEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});  // +10
      c.put({0x2b});
      c.op2(0xb6, mRecHc);
      c.put({0x2c});
      c.op2(0xb6, mRecHc);
      c.put({0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});  // +10 -> 20
      c.put({0x2b});
      c.op2(0xb6, mRecTs);
      c.op2(0x13, sRecExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});  // +10 -> 30

      // 2) SwitchBootstraps.typeSwitch: String->0, Integer->1, RecPt->2, null->-1 -> (0+1+2-1)=+2 -> 32
      c.op2(0x13, sHi);
      c.put({0x03});
      c.op2(0xba, idSw);
      c.put({0x00, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x10, 9});
      c.op2(0xb8, mBoxI);
      c.put({0x03});
      c.op2(0xba, idSw);
      c.put({0x00, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x2b, 0x03});
      c.op2(0xba, idSw);
      c.put({0x00, 0x00, 0x1a, 0x60, 0x3b});
      c.put({0x01, 0x03});
      c.op2(0xba, idSw);
      c.put({0x00, 0x00, 0x1a, 0x60, 0x3b});

      // 3) Interface default method: ImplSub.val() via IfaceA == 25, superVal() == 10 (+35 -> 67)
      c.op2(0xbb, cImpl);
      c.put({0x59});
      c.op2(0xb7, mImplInit);
      c.put({0x59});
      c.op2(0xb9, mIaVal);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});
      c.op2(0xb6, mSuperVal);
      c.put({0x1a, 0x60, 0x3b});

      // 4) String Java 11-15: strip().repeat(3) == "ababab" (+10), isBlank (+1), lines().count() == 3 (+3 -> 81)
      c.op2(0x13, sSp);
      c.op2(0xb6, mStrStrip);
      c.put({0x06});
      c.op2(0xb6, mStrRep);
      c.op2(0x13, sAb3);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.op2(0x13, sBlank);
      c.op2(0xb6, mStrBlank);
      c.put({0x1a, 0x60, 0x3b});
      c.op2(0x13, sMulti);
      c.op2(0xb6, mStrLines);
      c.op2(0xb9, mStCnt);
      c.put({0x01, 0x00, 0x88, 0x1a, 0x60, 0x3b});

      // 5) Throwable.addSuppressed / getSuppressed (+1 -> 82)
      c.op2(0xbb, cRe);
      c.put({0x59});
      c.op2(0x13, sHi);
      c.op2(0xb7, mReInit);
      c.put({0x59});
      c.op2(0xbb, cRe);
      c.put({0x59});
      c.op2(0x13, sHi);
      c.op2(0xb7, mReInit);
      c.op2(0xb6, mAddSup);
      c.op2(0xb6, mGetSup);
      c.put({0xbe, 0x1a, 0x60, 0x3b});

      // 6) RuntimeVisibleAnnotations: ModernTest.class.isAnnotationPresent(MyTag.class) (+1), getAnnotation(MyTag.class).rank() (+7 -> 90)
      c.op2(0x13, cw.thisCls);
      c.put({0x59});
      c.op2(0x13, cMyTag);
      c.op2(0xb6, mClsIsAnno);
      c.put({0x1a, 0x60, 0x3b});
      c.op2(0x13, cMyTag);
      c.op2(0xb6, mClsGetAnno);
      c.op2(0xb9, mTagRank);
      c.put({0x01, 0x00, 0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b));
      cw.addMethodAnno(0, "LMyTag;", {{uVal, 's', uOk}, {uRank, 'I', iSeven}});
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL ModernTest load\n"), 1;
    }
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("ModernTest"), "run", "()I", 90))
      return 1;
    // Also verify Method.isAnnotationPresent directly
    JClass* mc = rt.findClass("ModernTest");
    JClass* tc = rt.findClass("MyTag");
    if (mc->methods.empty() || !jvmFindAnnoInVec(mc->methods[0].annotations, tc))
      return fprintf(stderr, "FAIL Method RuntimeVisibleAnnotations\n"), 1;
    gHeap.freeAll();
  }

  // M6. Remaining edge-case coverage: Condition await/signal across threads, AtomicLong/Bool/Ref,
  //     LinkedBlockingQueue, CompletableFuture.thenCompose/allOf, SwitchBootstraps.enumSwitch,
  //     BigDecimal HALF_EVEN/FLOOR/CEILING/compareTo/equals, Adler32, Base64 URL, String.formatted,
  //     Files.copy/move, Collectors.toMap/averagingDouble (interp + JIT)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    auto colB = buildColorEnumClass();
    if (!rt.loadBytes(colB.data(), colB.size()))
      return 1;
    ClassWriter cw("EdgeTest");
    uint16_t mLmf = cw.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                 "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;"
                                 "Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)"
                                 "Ljava/lang/invoke/CallSite;");
    uint16_t mhLmf = cw.addMethodHandle(6, mLmf);
    uint16_t mhSig = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "EdgeTest", "signaler",
                                                        "(Ljava/util/concurrent/locks/ReentrantLock;"
                                                        "Ljava/util/concurrent/locks/Condition;"
                                                        "Ljava/util/concurrent/atomic/AtomicBoolean;)V"));
    uint16_t bsmSig = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("()V"), mhSig, cw.addMethodType("()V")});
    uint16_t idSig = cw.addInvokeDynamic(bsmSig, "run",
                                         "(Ljava/util/concurrent/locks/ReentrantLock;"
                                         "Ljava/util/concurrent/locks/Condition;"
                                         "Ljava/util/concurrent/atomic/AtomicBoolean;)Ljava/lang/Runnable;");
    uint16_t mhComp = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "EdgeTest", "composeNext", "(Ljava/lang/Integer;)Ljava/util/concurrent/CompletableFuture;"));
    uint16_t bsmComp = cw.addBootstrapMethod(mhLmf, {cw.addMethodType("(Ljava/lang/Object;)Ljava/lang/Object;"), mhComp, cw.addMethodType("(Ljava/lang/Integer;)Ljava/util/concurrent/CompletableFuture;")});
    uint16_t idComp = cw.addInvokeDynamic(bsmComp, "apply", "()Ljava/util/function/Function;");
    uint16_t mEsBsm = cw.addMember(CP_Methodref, "java/lang/runtime/SwitchBootstraps", "enumSwitch",
                                   "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;[Ljava/lang/Object;)"
                                   "Ljava/lang/invoke/CallSite;");
    uint16_t mhEsBsm = cw.addMethodHandle(6, mEsBsm);
    uint16_t bsmEsw = cw.addBootstrapMethod(mhEsBsm, {cw.addString("RED"), cw.addString("GREEN"), cw.addString("BLUE")});
    uint16_t idEsw = cw.addInvokeDynamic(bsmEsw, "enumSwitch", "(LColor;I)I");

    uint16_t cRl = cw.addClass("java/util/concurrent/locks/ReentrantLock");
    uint16_t mRlInit = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "<init>", "()V");
    uint16_t mRlLock = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "lock", "()V");
    uint16_t mRlUnlock = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "unlock", "()V");
    uint16_t mRlNewCond = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantLock", "newCondition", "()Ljava/util/concurrent/locks/Condition;");
    uint16_t mCondAwait = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/locks/Condition", "await", "()V");
    uint16_t mCondSig = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/locks/Condition", "signal", "()V");
    uint16_t cAb = cw.addClass("java/util/concurrent/atomic/AtomicBoolean");
    uint16_t mAbInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicBoolean", "<init>", "(Z)V");
    uint16_t mAbGet = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicBoolean", "get", "()Z");
    uint16_t mAbSet = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicBoolean", "set", "(Z)V");
    uint16_t cAl = cw.addClass("java/util/concurrent/atomic/AtomicLong");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicLong", "<init>", "(J)V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicLong", "addAndGet", "(J)J");
    uint16_t cAr = cw.addClass("java/util/concurrent/atomic/AtomicReference");
    uint16_t mArInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicReference", "<init>", "(Ljava/lang/Object;)V");
    uint16_t mArCas = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicReference", "compareAndSet", "(Ljava/lang/Object;Ljava/lang/Object;)Z");
    uint16_t cLbq = cw.addClass("java/util/concurrent/LinkedBlockingQueue");
    uint16_t mLbqInit = cw.addMember(CP_Methodref, "java/util/concurrent/LinkedBlockingQueue", "<init>", "()V");
    uint16_t mLbqOffer = cw.addMember(CP_Methodref, "java/util/concurrent/LinkedBlockingQueue", "offer", "(Ljava/lang/Object;)Z");
    uint16_t mLbqPoll = cw.addMember(CP_Methodref, "java/util/concurrent/LinkedBlockingQueue", "poll", "()Ljava/lang/Object;");
    uint16_t cTh = cw.addClass("java/lang/Thread");
    uint16_t mThInit = cw.addMember(CP_Methodref, "java/lang/Thread", "<init>", "(Ljava/lang/Runnable;)V");
    uint16_t mThStart = cw.addMember(CP_Methodref, "java/lang/Thread", "start", "()V");
    uint16_t mThJoin = cw.addMember(CP_Methodref, "java/lang/Thread", "join", "()V");
    uint16_t cCf = cw.addClass("java/util/concurrent/CompletableFuture");
    uint16_t mCfComp = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "completedFuture", "(Ljava/lang/Object;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfThenComp = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "thenCompose", "(Ljava/util/function/Function;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfAll = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "allOf", "([Ljava/util/concurrent/CompletableFuture;)Ljava/util/concurrent/CompletableFuture;");
    uint16_t mCfGet = cw.addMember(CP_Methodref, "java/util/concurrent/CompletableFuture", "get", "()Ljava/lang/Object;");
    uint16_t fColGreen = cw.addMember(CP_Fieldref, "Color", "GREEN", "LColor;");
    uint16_t cBd = cw.addClass("java/math/BigDecimal");
    uint16_t mBdInit = cw.addMember(CP_Methodref, "java/math/BigDecimal", "<init>", "(Ljava/lang/String;)V");
    uint16_t mBdScale = cw.addMember(CP_Methodref, "java/math/BigDecimal", "setScale", "(ILjava/math/RoundingMode;)Ljava/math/BigDecimal;");
    uint16_t mBdCmp = cw.addMember(CP_Methodref, "java/math/BigDecimal", "compareTo", "(Ljava/math/BigDecimal;)I");
    uint16_t mBdEq = cw.addMember(CP_Methodref, "java/math/BigDecimal", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mBdStr = cw.addMember(CP_Methodref, "java/math/BigDecimal", "toPlainString", "()Ljava/lang/String;");
    uint16_t fRmHe = cw.addMember(CP_Fieldref, "java/math/RoundingMode", "HALF_EVEN", "Ljava/math/RoundingMode;");
    uint16_t cAdl = cw.addClass("java/util/zip/Adler32");
    uint16_t mAdlInit = cw.addMember(CP_Methodref, "java/util/zip/Adler32", "<init>", "()V");
    uint16_t mAdlUpd = cw.addMember(CP_Methodref, "java/util/zip/Adler32", "update", "([B)V");
    uint16_t mAdlVal = cw.addMember(CP_Methodref, "java/util/zip/Adler32", "getValue", "()J");
    uint16_t mUrlEnc = cw.addMember(CP_Methodref, "java/util/Base64", "getUrlEncoder", "()Ljava/util/Base64$Encoder;");
    uint16_t mUrlDec = cw.addMember(CP_Methodref, "java/util/Base64", "getUrlDecoder", "()Ljava/util/Base64$Decoder;");
    uint16_t mEncStr = cw.addMember(CP_Methodref, "java/util/Base64$Encoder", "encodeToString", "([B)Ljava/lang/String;");
    uint16_t mDecStr = cw.addMember(CP_Methodref, "java/util/Base64$Decoder", "decode", "(Ljava/lang/String;)[B");
    uint16_t mStrFmt = cw.addMember(CP_Methodref, "java/lang/String", "formatted", "([Ljava/lang/Object;)Ljava/lang/String;");
    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "()[B");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t cObj = cw.addClass("java/lang/Object");
    uint16_t sA = cw.addString("a"), sB = cw.addString("b");
    uint16_t sBd25 = cw.addString("2.5"), sBd2 = cw.addString("2"), sBd10 = cw.addString("1.0"), sBd100 = cw.addString("1.00");
    uint16_t sWiki = cw.addString("Wikipedia"), sFmt = cw.addString("n=%d"), sFmtExp = cw.addString("n=42");

    {
      // signaler(lock, cond, flag): lock; flag.set(true); cond.signal(); unlock
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mRlLock);
      c.put({0x2c, 0x04});
      c.op2(0xb6, mAbSet);
      c.put({0x2b});
      c.op2(0xb9, mCondSig);
      c.put({0x01, 0x00, 0x2a});
      c.op2(0xb6, mRlUnlock);
      c.put({0xb1});
      cw.addMethod(0x0009, "signaler",
                   "(Ljava/util/concurrent/locks/ReentrantLock;"
                   "Ljava/util/concurrent/locks/Condition;"
                   "Ljava/util/concurrent/atomic/AtomicBoolean;)V",
                   4, 3, std::move(c.b));
    }
    {
      // composeNext(x) -> CompletableFuture.completedFuture(x + 5)
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mUnboxI);
      c.put({0x08, 0x60});
      c.op2(0xb8, mBoxI);
      c.op2(0xb8, mCfComp);
      c.put({0xb0});
      cw.addMethod(0x0009, "composeNext", "(Ljava/lang/Integer;)Ljava/util/concurrent/CompletableFuture;", 3, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0 (loc0)
      // 1) ReentrantLock + Condition await/signal across thread (+10)
      c.op2(0xbb, cRl);
      c.put({0x59});
      c.op2(0xb7, mRlInit);
      c.put({0x4c});  // loc1 = lock
      c.put({0x2b});
      c.op2(0xb6, mRlNewCond);
      c.put({0x4d});  // loc2 = cond
      c.op2(0xbb, cAb);
      c.put({0x59, 0x03});
      c.op2(0xb7, mAbInit);
      c.put({0x4e});  // loc3 = ready
      c.put({0x2b});
      c.op2(0xb6, mRlLock);
      c.op2(0xbb, cTh);
      c.put({0x59, 0x2b, 0x2c, 0x2d});
      c.op2(0xba, idSig);
      c.put({0x00, 0x00});
      c.op2(0xb7, mThInit);
      c.put({0x3a, 4, 0x19, 4});
      c.op2(0xb6, mThStart);
      size_t lpW = c.b.size();
      c.put({0x2d});
      c.op2(0xb6, mAbGet);
      size_t brW = c.br(0x9a);
      c.put({0x2c});
      c.op2(0xb9, mCondAwait);
      c.put({0x01, 0x00});
      c.patchBr(c.br(0xa7), lpW);
      c.patchBr(brW, c.b.size());
      c.put({0x2b});
      c.op2(0xb6, mRlUnlock);
      c.put({0x19, 4});
      c.op2(0xb6, mThJoin);
      c.put({0x2d});
      c.op2(0xb6, mAbGet);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // 2) AtomicLong(10).addAndGet(5)=15 + AtomicReference("a").compareAndSet("a","b")=1 + LinkedBlockingQueue offer/poll(7)=7 (+23 -> 33)
      c.op2(0xbb, cAl);
      c.put({0x59, 0x10, 10, 0x85});
      c.op2(0xb7, mAlInit);
      c.put({0x08, 0x85});
      c.op2(0xb6, mAlAdd);
      c.put({0x88, 0x1a, 0x60, 0x3b});
      c.op2(0xbb, cAr);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0xb7, mArInit);
      c.op2(0x13, sA);
      c.op2(0x13, sB);
      c.op2(0xb6, mArCas);
      c.put({0x1a, 0x60, 0x3b});
      c.op2(0xbb, cLbq);
      c.put({0x59});
      c.op2(0xb7, mLbqInit);
      c.put({0x59, 0x10, 7});
      c.op2(0xb8, mBoxI);
      c.op2(0xb6, mLbqOffer);
      c.put({0x57});
      c.op2(0xb6, mLbqPoll);
      c.op2(0xb6, mUnboxI);
      c.put({0x1a, 0x60, 0x3b});

      // 3) CompletableFuture.completedFuture(10).thenCompose(+5) + allOf -> 15 (+15 -> 48)
      c.put({0x10, 10});
      c.op2(0xb8, mBoxI);
      c.op2(0xb8, mCfComp);
      c.op2(0xba, idComp);
      c.put({0x00, 0x00});
      c.op2(0xb6, mCfThenComp);
      c.put({0x3a, 5});  // loc5 = cf
      c.put({0x04});
      c.op2(0xbd, cCf);
      c.put({0x59, 0x03, 0x19, 5, 0x53});
      c.op2(0xb8, mCfAll);
      c.op2(0xb6, mCfGet);
      c.put({0x57, 0x19, 5});
      c.op2(0xb6, mCfGet);
      c.op2(0xb6, mUnboxI);
      c.put({0x1a, 0x60, 0x3b});

      // 4) SwitchBootstraps.enumSwitch(Color.GREEN, 0) == 1 (+1 -> 49)
      c.op2(0xb2, fColGreen);
      c.put({0x03});
      c.op2(0xba, idEsw);
      c.put({0x00, 0x00, 0x1a, 0x60, 0x3b});

      // 5) BigDecimal HALF_EVEN("2.5" -> "2") (+10), compareTo("1.0","1.00")==0 && !equals (+10 -> 69)
      c.op2(0xbb, cBd);
      c.put({0x59});
      c.op2(0x13, sBd25);
      c.op2(0xb7, mBdInit);
      c.put({0x03});
      c.op2(0xb2, fRmHe);
      c.op2(0xb6, mBdScale);
      c.op2(0xb6, mBdStr);
      c.op2(0x13, sBd2);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.op2(0xbb, cBd);
      c.put({0x59});
      c.op2(0x13, sBd10);
      c.op2(0xb7, mBdInit);
      c.put({0x3a, 4});
      c.op2(0xbb, cBd);
      c.put({0x59});
      c.op2(0x13, sBd100);
      c.op2(0xb7, mBdInit);
      c.put({0x3a, 5});
      c.put({0x19, 4, 0x19, 5});
      c.op2(0xb6, mBdCmp);
      size_t brBd1 = c.br(0x9a);
      c.put({0x19, 4, 0x19, 5});
      c.op2(0xb6, mBdEq);
      size_t brBd2 = c.br(0x9a);
      c.put({0x1a, 0x10, 10, 0x60, 0x3b});
      c.patchBr(brBd1, c.b.size());
      c.patchBr(brBd2, c.b.size());

      // 6) Adler32("Wikipedia") == 0x11E60398 (+10 -> 79)
      c.op2(0xbb, cAdl);
      c.put({0x59});
      c.op2(0xb7, mAdlInit);
      c.put({0x59});
      c.op2(0x13, sWiki);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mAdlUpd);
      c.op2(0xb6, mAdlVal);
      c.put({0x88});
      uint16_t kAdl = cw.addInt(0x11E60398);
      c.op2(0x13, kAdl);
      c.put({0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // 7) Base64 URL round-trip ("Wikipedia" len=9) (+9) + String.formatted("n=%d", 42) == "n=42" (+10 -> 98)
      c.op2(0xb8, mUrlDec);
      c.op2(0xb8, mUrlEnc);
      c.op2(0x13, sWiki);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mEncStr);
      c.op2(0xb6, mDecStr);
      c.put({0xbe, 0x1a, 0x60, 0x3b});
      c.op2(0x13, sFmt);
      c.put({0x04});
      c.op2(0xbd, cObj);
      c.put({0x59, 0x03, 0x10, 42});
      c.op2(0xb8, mBoxI);
      c.put({0x53});
      c.op2(0xb6, mStrFmt);
      c.op2(0x13, sFmtExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 6, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL EdgeTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("EdgeTest"), "run", "()I", 98))
      return 1;
    gHeap.freeAll();
  }
  return 0;
}

__attribute__((noinline, cold)) static int runRound2StdlibFeatureTests(bool verifyIr, bool dumpIr) {
  auto runInterpAndJit = [&](JvmRuntime& rt, JClass* cls, const char* mn, const char* md, int32_t expected) -> bool {
    JMethod* m = rt.findMethod(cls, mn, md);
    if (!m || !m->jitFn)
      return fprintf(stderr, "FAIL %s.%s not JIT-compiled\n", cls->name.c_str(), mn), false;
    bool saved = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *cls, *m, {}).i();
    rt.jitEnabled = saved;
    int32_t jv = (int32_t)((intptr_t (*)())m->jitFn)();
    if (iv != expected || jv != expected)
      return fprintf(stderr, "FAIL %s.%s: interp=%d jit=%d expected=%d\n", cls->name.c_str(), mn, iv, jv, expected), false;
    return true;
  };

  // R1. Crypto (SHA-256/512/1, MD5, MessageDigest.isEqual, Mac HMAC, SecureRandom, HexFormat, UUID)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("CryptoTest");
    uint16_t mMdGet = cw.addMember(CP_Methodref, "java/security/MessageDigest", "getInstance", "(Ljava/lang/String;)Ljava/security/MessageDigest;");
    uint16_t mMdUpd = cw.addMember(CP_Methodref, "java/security/MessageDigest", "update", "([B)V");
    uint16_t mMdDig = cw.addMember(CP_Methodref, "java/security/MessageDigest", "digest", "()[B");
    uint16_t mMdDig1 = cw.addMember(CP_Methodref, "java/security/MessageDigest", "digest", "([B)[B");
    uint16_t mMdEq = cw.addMember(CP_Methodref, "java/security/MessageDigest", "isEqual", "([B[B)Z");
    uint16_t mMdLen = cw.addMember(CP_Methodref, "java/security/MessageDigest", "getDigestLength", "()I");
    uint16_t mMacGet = cw.addMember(CP_Methodref, "javax/crypto/Mac", "getInstance", "(Ljava/lang/String;)Ljavax/crypto/Mac;");
    uint16_t mMacInit = cw.addMember(CP_Methodref, "javax/crypto/Mac", "init", "(Ljava/security/Key;)V");
    uint16_t mMacFin = cw.addMember(CP_Methodref, "javax/crypto/Mac", "doFinal", "([B)[B");
    uint16_t cSks = cw.addClass("javax/crypto/spec/SecretKeySpec");
    uint16_t mSksInit = cw.addMember(CP_Methodref, "javax/crypto/spec/SecretKeySpec", "<init>", "([BLjava/lang/String;)V");
    uint16_t cSr = cw.addClass("java/security/SecureRandom");
    uint16_t mSrInit = cw.addMember(CP_Methodref, "java/security/SecureRandom", "<init>", "()V");
    uint16_t mSrBytes = cw.addMember(CP_Methodref, "java/security/SecureRandom", "nextBytes", "([B)V");
    uint16_t mSrInt = cw.addMember(CP_Methodref, "java/security/SecureRandom", "nextInt", "(I)I");
    uint16_t mHfOf = cw.addMember(CP_Methodref, "java/util/HexFormat", "of", "()Ljava/util/HexFormat;");
    uint16_t mHfDel = cw.addMember(CP_Methodref, "java/util/HexFormat", "ofDelimiter", "(Ljava/lang/String;)Ljava/util/HexFormat;");
    uint16_t mHfUp = cw.addMember(CP_Methodref, "java/util/HexFormat", "withUpperCase", "()Ljava/util/HexFormat;");
    uint16_t mHfFmt = cw.addMember(CP_Methodref, "java/util/HexFormat", "formatHex", "([B)Ljava/lang/String;");
    uint16_t mHfParse = cw.addMember(CP_Methodref, "java/util/HexFormat", "parseHex", "(Ljava/lang/CharSequence;)[B");
    uint16_t mHfDigI = cw.addMember(CP_Methodref, "java/util/HexFormat", "toHexDigits", "(I)Ljava/lang/String;");
    uint16_t mUuidRnd = cw.addMember(CP_Methodref, "java/util/UUID", "randomUUID", "()Ljava/util/UUID;");
    uint16_t mUuidFrom = cw.addMember(CP_Methodref, "java/util/UUID", "fromString", "(Ljava/lang/String;)Ljava/util/UUID;");
    uint16_t mUuidName = cw.addMember(CP_Methodref, "java/util/UUID", "nameUUIDFromBytes", "([B)Ljava/util/UUID;");
    uint16_t mUuidVer = cw.addMember(CP_Methodref, "java/util/UUID", "version", "()I");
    uint16_t mUuidVar = cw.addMember(CP_Methodref, "java/util/UUID", "variant", "()I");
    uint16_t mUuidStr = cw.addMember(CP_Methodref, "java/util/UUID", "toString", "()Ljava/lang/String;");
    uint16_t mUuidEq = cw.addMember(CP_Methodref, "java/util/UUID", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "()[B");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mStrSw = cw.addMember(CP_Methodref, "java/lang/String", "startsWith", "(Ljava/lang/String;)Z");
    uint16_t sSha256 = cw.addString("SHA-256"), sSha512 = cw.addString("SHA-512"), sSha1 = cw.addString("SHA-1"), sMd5 = cw.addString("MD5");
    uint16_t sAbc = cw.addString("abc");
    uint16_t sSha256Exp = cw.addString("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    uint16_t sSha512Pre = cw.addString("ddaf35a193617abacc417349ae204131");
    uint16_t sSha1Exp = cw.addString("a9993e364706816aba3e25717850c26c9cd0d89d");
    uint16_t sMd5Exp = cw.addString("900150983cd24fb0d6963f7d28e17f72");
    uint16_t sHmac256 = cw.addString("HmacSHA256"), sHmac1 = cw.addString("HmacSHA1"), sHmac512 = cw.addString("HmacSHA512");
    uint16_t sKey = cw.addString("key"), sFox = cw.addString("The quick brown fox jumps over the lazy dog");
    uint16_t sHmac256Exp = cw.addString("f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8");
    uint16_t sHmac1Exp = cw.addString("de7c9b85b8b78aa6bc8a7a36f70a90701c9db4d9");
    uint16_t sColon = cw.addString(":"), sDeadBeef = cw.addString("DE:AD:BE:EF"), sHexIntExp = cw.addString("00001a2b");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0 (loc 0)
      c.op2(0xb8, mHfOf);
      c.put({0x4c});  // loc 1 = HexFormat.of()

      // SHA-256("abc") -> +10
      c.op2(0x13, sSha256);
      c.op2(0xb8, mMdGet);
      c.put({0x4d, 0x2c});
      c.op2(0x13, sAbc);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMdUpd);
      c.put({0x2c});
      c.op2(0xb6, mMdDig);
      c.put({0x4e});  // loc 3 = sha256 bytes
      c.put({0x2b, 0x2d});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sSha256Exp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // SHA-512("abc") startsWith & len==64 -> +10
      c.op2(0x13, sSha512);
      c.op2(0xb8, mMdGet);
      c.put({0x59});
      c.op2(0xb6, mMdLen);
      c.put({0x10, 64, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.op2(0x13, sAbc);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMdDig1);
      c.put({0x2b, 0x5f});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sSha512Pre);
      c.op2(0xb6, mStrSw);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      // SHA-1("abc") -> +10
      c.op2(0x13, sSha1);
      c.op2(0xb8, mMdGet);
      c.op2(0x13, sAbc);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMdDig1);
      c.put({0x2b, 0x5f});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sSha1Exp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // MD5("abc") + MessageDigest.isEqual -> +15
      c.op2(0x13, sMd5);
      c.op2(0xb8, mMdGet);
      c.op2(0x13, sAbc);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMdDig1);
      c.put({0x3a, 4});
      c.put({0x2b, 0x19, 4});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sMd5Exp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2d, 0x2d});
      c.op2(0xb8, mMdEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      // HMAC-SHA256 + HMAC-SHA1 + HMAC-SHA512 -> +25
      c.op2(0x13, sHmac256);
      c.op2(0xb8, mMacGet);
      c.put({0x59});
      c.op2(0xbb, cSks);
      c.put({0x59});
      c.op2(0x13, sKey);
      c.op2(0xb6, mStrBytes);
      c.op2(0x13, sHmac256);
      c.op2(0xb7, mSksInit);
      c.op2(0xb6, mMacInit);
      c.op2(0x13, sFox);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMacFin);
      c.put({0x2b, 0x5f});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sHmac256Exp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      c.op2(0x13, sHmac1);
      c.op2(0xb8, mMacGet);
      c.put({0x59});
      c.op2(0xbb, cSks);
      c.put({0x59});
      c.op2(0x13, sKey);
      c.op2(0xb6, mStrBytes);
      c.op2(0x13, sHmac1);
      c.op2(0xb7, mSksInit);
      c.op2(0xb6, mMacInit);
      c.op2(0x13, sFox);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMacFin);
      c.put({0x2b, 0x5f});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sHmac1Exp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      c.op2(0x13, sHmac512);
      c.op2(0xb8, mMacGet);
      c.put({0x59});
      c.op2(0xbb, cSks);
      c.put({0x59});
      c.op2(0x13, sKey);
      c.op2(0xb6, mStrBytes);
      c.op2(0x13, sHmac512);
      c.op2(0xb7, mSksInit);
      c.op2(0xb6, mMacInit);
      c.op2(0x13, sFox);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mMacFin);
      c.put({0xbe, 0x10, 64, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      // HexFormat delimiter + uppercase + parseHex + toHexDigits -> +15
      c.op2(0x13, sColon);
      c.op2(0xb8, mHfDel);
      c.op2(0xb6, mHfUp);
      c.put({0x3a, 5});
      c.put({0x19, 5});
      c.op2(0x13, sDeadBeef);
      c.op2(0xb6, mHfParse);
      c.put({0x19, 5, 0x5f});
      c.op2(0xb6, mHfFmt);
      c.op2(0x13, sDeadBeef);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2b, 0x11, 0x1a, 0x2b});
      c.op2(0xb6, mHfDigI);
      c.op2(0x13, sHexIntExp);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      // SecureRandom + UUID (v4 random, fromString round-trip, v3 nameUUIDFromBytes) -> +20
      c.op2(0xbb, cSr);
      c.put({0x59});
      c.op2(0xb7, mSrInit);
      c.put({0x59, 0x10, 16, 0xbc, 8});
      c.op2(0xb6, mSrBytes);
      c.put({0x10, 100});
      c.op2(0xb6, mSrInt);
      c.put({0x9b, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // >= 0 -> +5

      c.op2(0xb8, mUuidRnd);
      c.put({0x3a, 6});
      c.put({0x19, 6});
      c.op2(0xb6, mUuidVer);  // 4
      c.put({0x19, 6});
      c.op2(0xb6, mUuidVar);  // 2 -> +6
      c.put({0x60, 0x1a, 0x60, 0x3b});
      c.put({0x19, 6});
      c.op2(0xb6, mUuidStr);
      c.op2(0xb8, mUuidFrom);
      c.put({0x19, 6});
      c.op2(0xb6, mUuidEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      c.op2(0x13, sAbc);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb8, mUuidName);
      c.op2(0xb6, mUuidVer);                  // 3
      c.put({0x04, 0x60, 0x1a, 0x60, 0x3b});  // +4 -> total 105

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 8, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL CryptoTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("CryptoTest"), "run", "()I", 105))
      return 1;
    gHeap.freeAll();
  }

  // R2. java.net (URI, URL, URLEncoder/Decoder, InetAddress, InetSocketAddress, ServerSocket+Socket)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("NetTest");
    uint16_t mUriCreate = cw.addMember(CP_Methodref, "java/net/URI", "create", "(Ljava/lang/String;)Ljava/net/URI;");
    uint16_t mUriScheme = cw.addMember(CP_Methodref, "java/net/URI", "getScheme", "()Ljava/lang/String;");
    uint16_t mUriUser = cw.addMember(CP_Methodref, "java/net/URI", "getUserInfo", "()Ljava/lang/String;");
    uint16_t mUriHost = cw.addMember(CP_Methodref, "java/net/URI", "getHost", "()Ljava/lang/String;");
    uint16_t mUriPort = cw.addMember(CP_Methodref, "java/net/URI", "getPort", "()I");
    uint16_t mUriQuery = cw.addMember(CP_Methodref, "java/net/URI", "getQuery", "()Ljava/lang/String;");
    uint16_t mUriFrag = cw.addMember(CP_Methodref, "java/net/URI", "getFragment", "()Ljava/lang/String;");
    uint16_t mUriNorm = cw.addMember(CP_Methodref, "java/net/URI", "normalize", "()Ljava/net/URI;");
    uint16_t mUriPath = cw.addMember(CP_Methodref, "java/net/URI", "getPath", "()Ljava/lang/String;");
    uint16_t mUriRes = cw.addMember(CP_Methodref, "java/net/URI", "resolve", "(Ljava/lang/String;)Ljava/net/URI;");
    uint16_t mUriToUrl = cw.addMember(CP_Methodref, "java/net/URI", "toURL", "()Ljava/net/URL;");
    uint16_t mUriStr = cw.addMember(CP_Methodref, "java/net/URI", "toString", "()Ljava/lang/String;");
    uint16_t mUrlProto = cw.addMember(CP_Methodref, "java/net/URL", "getProtocol", "()Ljava/lang/String;");
    uint16_t mUrlToUri = cw.addMember(CP_Methodref, "java/net/URL", "toURI", "()Ljava/net/URI;");
    uint16_t mUriEq = cw.addMember(CP_Methodref, "java/net/URI", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mEnc = cw.addMember(CP_Methodref, "java/net/URLEncoder", "encode", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mDec = cw.addMember(CP_Methodref, "java/net/URLDecoder", "decode", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mIaGet = cw.addMember(CP_Methodref, "java/net/InetAddress", "getByName", "(Ljava/lang/String;)Ljava/net/InetAddress;");
    uint16_t mIaLo = cw.addMember(CP_Methodref, "java/net/InetAddress", "isLoopbackAddress", "()Z");
    uint16_t cIsa = cw.addClass("java/net/InetSocketAddress");
    uint16_t mIsaInit = cw.addMember(CP_Methodref, "java/net/InetSocketAddress", "<init>", "(Ljava/lang/String;I)V");
    uint16_t mIsaPort = cw.addMember(CP_Methodref, "java/net/InetSocketAddress", "getPort", "()I");
    uint16_t cSs = cw.addClass("java/net/ServerSocket");
    uint16_t mSsInit = cw.addMember(CP_Methodref, "java/net/ServerSocket", "<init>", "(I)V");
    uint16_t mSsPort = cw.addMember(CP_Methodref, "java/net/ServerSocket", "getLocalPort", "()I");
    uint16_t mSsClose = cw.addMember(CP_Methodref, "java/net/ServerSocket", "close", "()V");
    uint16_t cIoe = cw.addClass("java/io/IOException");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sFull = cw.addString("https://user@example.com:8443/a/b/../c?k=1%202#sec");
    uint16_t sHttps = cw.addString("https"), sUser = cw.addString("user"), sHost = cw.addString("example.com");
    uint16_t sQ = cw.addString("k=1 2"), sSec = cw.addString("sec"), sNormP = cw.addString("/a/c");
    uint16_t sBase = cw.addString("https://example.com/a/b/c"), sRel = cw.addString("../d?x=1");
    uint16_t sResExp = cw.addString("https://example.com/a/d?x=1");
    uint16_t sUtf8 = cw.addString("UTF-8"), sRawQ = cw.addString("a b+c/d"), sEncExp = cw.addString("a+b%2Bc%2Fd");
    uint16_t sLoIp = cw.addString("127.0.0.1");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      c.op2(0x13, sFull);
      c.op2(0xb8, mUriCreate);
      c.put({0x4c});  // loc 1 = uri
      auto addEq = [&](uint16_t getter, uint16_t expStr, uint8_t pts) {
        c.put({0x2b});
        c.op2(0xb6, getter);
        c.op2(0x13, expStr);
        c.op2(0xb6, mStrEq);
        c.put({0x10, pts, 0x68, 0x1a, 0x60, 0x3b});
      };
      addEq(mUriScheme, sHttps, 5);
      addEq(mUriUser, sUser, 5);
      addEq(mUriHost, sHost, 5);
      addEq(mUriQuery, sQ, 5);
      addEq(mUriFrag, sSec, 5);
      // getPort() == 8443 -> +5 (total 30)
      c.put({0x2b});
      c.op2(0xb6, mUriPort);
      c.put({0x11, 0x20, 0xfb, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      // normalize().getPath() == "/a/c" -> +10 (40)
      c.put({0x2b});
      c.op2(0xb6, mUriNorm);
      c.op2(0xb6, mUriPath);
      c.op2(0x13, sNormP);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      // resolve -> +10 (50)
      c.op2(0x13, sBase);
      c.op2(0xb8, mUriCreate);
      c.op2(0x13, sRel);
      c.op2(0xb6, mUriRes);
      c.op2(0xb6, mUriStr);
      c.op2(0x13, sResExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      // toURL().getProtocol() + toURI().equals(uri) -> +10 (60)
      c.put({0x2b});
      c.op2(0xb6, mUriToUrl);
      c.put({0x59});
      c.op2(0xb6, mUrlProto);
      c.op2(0x13, sHttps);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});
      c.op2(0xb6, mUrlToUri);
      c.put({0x2b});
      c.op2(0xb6, mUriEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});
      // URLEncoder & URLDecoder -> +20 (80)
      c.op2(0x13, sRawQ);
      c.op2(0x13, sUtf8);
      c.op2(0xb8, mEnc);
      c.put({0x59});
      c.op2(0x13, sEncExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.op2(0x13, sUtf8);
      c.op2(0xb8, mDec);
      c.op2(0x13, sRawQ);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      // InetAddress & InetSocketAddress -> +10 (90)
      c.op2(0x13, sLoIp);
      c.op2(0xb8, mIaGet);
      c.op2(0xb6, mIaLo);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});
      c.op2(0xbb, cIsa);
      c.put({0x59});
      c.op2(0x13, sLoIp);
      c.put({0x11, 0x1f, 0x90});
      c.op2(0xb7, mIsaInit);
      c.op2(0xb6, mIsaPort);
      c.put({0x11, 0x1f, 0x90, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      // ServerSocket(0) bind/close (gracefully handles sandbox IOException) -> +10 (100)
      uint16_t tryStart = (uint16_t)c.b.size();
      c.op2(0xbb, cSs);
      c.put({0x59, 0x03});
      c.op2(0xb7, mSsInit);
      c.put({0x59});
      c.op2(0xb6, mSsPort);
      c.put({0x9e, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.op2(0xb6, mSsClose);
      uint16_t tryEnd = (uint16_t)c.b.size();
      size_t brDone = c.br(0xa7);
      uint16_t catchPc = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});  // caught IOException cleanly in sandbox -> +10
      c.patchBr(brDone, c.b.size());
      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b), {{tryStart, tryEnd, catchPc, cIoe}});
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL NetTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("NetTest"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // R3. ProcessBuilder, Process & Runtime
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("ProcTest");
    uint16_t cPb = cw.addClass("java/lang/ProcessBuilder");
    uint16_t cStr = cw.addClass("java/lang/String");
    uint16_t mPbInit = cw.addMember(CP_Methodref, "java/lang/ProcessBuilder", "<init>", "([Ljava/lang/String;)V");
    uint16_t mPbRedir = cw.addMember(CP_Methodref, "java/lang/ProcessBuilder", "redirectErrorStream", "(Z)Ljava/lang/ProcessBuilder;");
    uint16_t mPbStart = cw.addMember(CP_Methodref, "java/lang/ProcessBuilder", "start", "()Ljava/lang/Process;");
    uint16_t mPrIn = cw.addMember(CP_Methodref, "java/lang/Process", "getInputStream", "()Ljava/io/InputStream;");
    uint16_t mPrWait = cw.addMember(CP_Methodref, "java/lang/Process", "waitFor", "()I");
    uint16_t mPrExit = cw.addMember(CP_Methodref, "java/lang/Process", "exitValue", "()I");
    uint16_t mPrPid = cw.addMember(CP_Methodref, "java/lang/Process", "pid", "()J");
    uint16_t mPrAlive = cw.addMember(CP_Methodref, "java/lang/Process", "isAlive", "()Z");
    uint16_t cBr = cw.addClass("java/io/BufferedReader");
    uint16_t mBrInit = cw.addMember(CP_Methodref, "java/io/BufferedReader", "<init>", "(Ljava/io/Reader;)V");
    uint16_t mBrLine = cw.addMember(CP_Methodref, "java/io/BufferedReader", "readLine", "()Ljava/lang/String;");
    uint16_t mBrClose = cw.addMember(CP_Methodref, "java/io/BufferedReader", "close", "()V");
    uint16_t cIsr = cw.addClass("java/io/InputStreamReader");
    uint16_t mIsrInit = cw.addMember(CP_Methodref, "java/io/InputStreamReader", "<init>", "(Ljava/io/InputStream;)V");
    uint16_t mRtGet = cw.addMember(CP_Methodref, "java/lang/Runtime", "getRuntime", "()Ljava/lang/Runtime;");
    uint16_t mRtCpu = cw.addMember(CP_Methodref, "java/lang/Runtime", "availableProcessors", "()I");
    uint16_t mRtTot = cw.addMember(CP_Methodref, "java/lang/Runtime", "totalMemory", "()J");
    uint16_t mRtMax = cw.addMember(CP_Methodref, "java/lang/Runtime", "maxMemory", "()J");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sEcho = cw.addString("/bin/echo"), sHi = cw.addString("hello"), sRivr = cw.addString("rivr"), sExp = cw.addString("hello rivr");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      c.op2(0xbb, cPb);
      c.put({0x59, 0x06});  // array of 3 strings
      c.op2(0xbd, cStr);
      c.put({0x59, 0x03});
      c.op2(0x13, sEcho);
      c.put({0x53, 0x59, 0x04});
      c.op2(0x13, sHi);
      c.put({0x53, 0x59, 0x05});
      c.op2(0x13, sRivr);
      c.put({0x53});
      c.op2(0xb7, mPbInit);
      c.put({0x04});
      c.op2(0xb6, mPbRedir);
      c.op2(0xb6, mPbStart);
      c.put({0x4c});  // loc 1 = Process
      // BufferedReader(InputStreamReader(p.getInputStream())).readLine()
      c.op2(0xbb, cBr);
      c.put({0x59});
      c.op2(0xbb, cIsr);
      c.put({0x59, 0x2b});
      c.op2(0xb6, mPrIn);
      c.op2(0xb7, mIsrInit);
      c.op2(0xb7, mBrInit);
      c.put({0x59});
      c.op2(0xb6, mBrLine);
      c.op2(0x13, sExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 20, 0x68, 0x1a, 0x60, 0x3b});  // +20
      c.op2(0xb6, mBrClose);
      // waitFor() == 0 && exitValue() == 0 && pid() > 0 && !isAlive() -> +30 (50)
      c.put({0x2b});
      c.op2(0xb6, mPrWait);
      c.put({0x9a, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb6, mPrExit);
      c.put({0x9a, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb6, mPrPid);
      c.put({0x09, 0x94, 0x9e, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb6, mPrAlive);
      c.put({0x9a, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      // Runtime.getRuntime(): availableProcessors >= 1, maxMemory >= totalMemory > 0 -> +20 (70)
      c.op2(0xb8, mRtGet);
      c.put({0x4d, 0x2c});
      c.op2(0xb6, mRtCpu);
      c.put({0x9e, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0xb6, mRtMax);
      c.put({0x2c});
      c.op2(0xb6, mRtTot);
      c.put({0x94, 0x9b, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL ProcTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("ProcTest"), "run", "()I", 70))
      return 1;
    gHeap.freeAll();
  }

  // R4. DataInput/OutputStream, StringReader/Writer, CharArrayReader/Writer, Pushback, Pipe, RandomAccessFile, File, ZIP, Deflater/Inflater, FileChannel, ByteBuffer views
  {
    std::string workDir = "tmp/jvm_r2_io_test";
    std::string rafPath = workDir + "/raf.bin";
    std::string zipPath = workDir + "/arch.zip";
    std::string fc1Path = workDir + "/fc1.bin";
    std::string fc2Path = workDir + "/fc2.bin";
    mkdir("tmp", 0755);
    mkdir(workDir.c_str(), 0755);
    unlink(rafPath.c_str());
    unlink(zipPath.c_str());
    unlink(fc1Path.c_str());
    unlink(fc2Path.c_str());

    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("IoZipNioTest");
    uint16_t cBaos = cw.addClass("java/io/ByteArrayOutputStream"), cBais = cw.addClass("java/io/ByteArrayInputStream");
    uint16_t cDos = cw.addClass("java/io/DataOutputStream"), cDis = cw.addClass("java/io/DataInputStream");
    uint16_t cSw = cw.addClass("java/io/StringWriter"), cSr = cw.addClass("java/io/StringReader");
    uint16_t cCaw = cw.addClass("java/io/CharArrayWriter"), cCar = cw.addClass("java/io/CharArrayReader");
    uint16_t cPbis = cw.addClass("java/io/PushbackInputStream");
    uint16_t cPis = cw.addClass("java/io/PipedInputStream"), cPos = cw.addClass("java/io/PipedOutputStream");
    uint16_t cRaf = cw.addClass("java/io/RandomAccessFile"), cFile = cw.addClass("java/io/File");
    uint16_t cZos = cw.addClass("java/util/zip/ZipOutputStream"), cZis = cw.addClass("java/util/zip/ZipInputStream");
    uint16_t cZe = cw.addClass("java/util/zip/ZipEntry"), cZf = cw.addClass("java/util/zip/ZipFile");
    uint16_t cDef = cw.addClass("java/util/zip/Deflater"), cInf = cw.addClass("java/util/zip/Inflater");
    uint16_t cFos = cw.addClass("java/io/FileOutputStream"), cFis = cw.addClass("java/io/FileInputStream");
    uint16_t cOo = cw.addClass("java/nio/file/OpenOption");
    uint16_t fOoRd = cw.addMember(CP_Fieldref, "java/nio/file/StandardOpenOption", "READ", "Ljava/nio/file/StandardOpenOption;");
    uint16_t fOoWr = cw.addMember(CP_Fieldref, "java/nio/file/StandardOpenOption", "WRITE", "Ljava/nio/file/StandardOpenOption;");
    uint16_t fOoCr = cw.addMember(CP_Fieldref, "java/nio/file/StandardOpenOption", "CREATE", "Ljava/nio/file/StandardOpenOption;");
    uint16_t fOoTr = cw.addMember(CP_Fieldref, "java/nio/file/StandardOpenOption", "TRUNCATE_EXISTING", "Ljava/nio/file/StandardOpenOption;");
    uint16_t mBaosInit = cw.addMember(CP_Methodref, "java/io/ByteArrayOutputStream", "<init>", "()V");
    uint16_t mBaosArr = cw.addMember(CP_Methodref, "java/io/ByteArrayOutputStream", "toByteArray", "()[B");
    uint16_t mBaisInit = cw.addMember(CP_Methodref, "java/io/ByteArrayInputStream", "<init>", "([B)V");
    uint16_t mDosInit = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "<init>", "(Ljava/io/OutputStream;)V");
    uint16_t mDosBool = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeBoolean", "(Z)V");
    uint16_t mDosByte = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeByte", "(I)V");
    uint16_t mDosShort = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeShort", "(I)V");
    uint16_t mDosInt = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeInt", "(I)V");
    uint16_t mDosLong = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeLong", "(J)V");
    uint16_t mDosDbl = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeDouble", "(D)V");
    uint16_t mDosUtf = cw.addMember(CP_Methodref, "java/io/DataOutputStream", "writeUTF", "(Ljava/lang/String;)V");
    uint16_t mDisInit = cw.addMember(CP_Methodref, "java/io/DataInputStream", "<init>", "(Ljava/io/InputStream;)V");
    uint16_t mDisBool = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readBoolean", "()Z");
    uint16_t mDisByte = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readByte", "()B");
    uint16_t mDisShort = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readShort", "()S");
    uint16_t mDisInt = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readInt", "()I");
    uint16_t mDisLong = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readLong", "()J");
    uint16_t mDisDbl = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readDouble", "()D");
    uint16_t mDisUtf = cw.addMember(CP_Methodref, "java/io/DataInputStream", "readUTF", "()Ljava/lang/String;");
    uint16_t mSwInit = cw.addMember(CP_Methodref, "java/io/StringWriter", "<init>", "()V");
    uint16_t mSwWr = cw.addMember(CP_Methodref, "java/io/StringWriter", "write", "(Ljava/lang/String;)V");
    uint16_t mSwStr = cw.addMember(CP_Methodref, "java/io/StringWriter", "toString", "()Ljava/lang/String;");
    uint16_t mSrInit = cw.addMember(CP_Methodref, "java/io/StringReader", "<init>", "(Ljava/lang/String;)V");
    uint16_t mSrRd = cw.addMember(CP_Methodref, "java/io/StringReader", "read", "()I");
    uint16_t mCawInit = cw.addMember(CP_Methodref, "java/io/CharArrayWriter", "<init>", "()V");
    uint16_t mCawWr = cw.addMember(CP_Methodref, "java/io/CharArrayWriter", "write", "(Ljava/lang/String;)V");
    uint16_t mCawArr = cw.addMember(CP_Methodref, "java/io/CharArrayWriter", "toCharArray", "()[C");
    uint16_t mCarInit = cw.addMember(CP_Methodref, "java/io/CharArrayReader", "<init>", "([C)V");
    uint16_t mCarRd = cw.addMember(CP_Methodref, "java/io/CharArrayReader", "read", "()I");
    uint16_t mPbInit = cw.addMember(CP_Methodref, "java/io/PushbackInputStream", "<init>", "(Ljava/io/InputStream;)V");
    uint16_t mPbRd = cw.addMember(CP_Methodref, "java/io/PushbackInputStream", "read", "()I");
    uint16_t mPbUnr = cw.addMember(CP_Methodref, "java/io/PushbackInputStream", "unread", "(I)V");
    uint16_t mPisInit = cw.addMember(CP_Methodref, "java/io/PipedInputStream", "<init>", "()V");
    uint16_t mPosInit = cw.addMember(CP_Methodref, "java/io/PipedOutputStream", "<init>", "(Ljava/io/PipedInputStream;)V");
    uint16_t mPosWr = cw.addMember(CP_Methodref, "java/io/PipedOutputStream", "write", "(I)V");
    uint16_t mPosCl = cw.addMember(CP_Methodref, "java/io/PipedOutputStream", "close", "()V");
    uint16_t mPisRd = cw.addMember(CP_Methodref, "java/io/PipedInputStream", "read", "()I");
    uint16_t mRafInit = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "<init>", "(Ljava/lang/String;Ljava/lang/String;)V");
    uint16_t mRafWrI = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "writeInt", "(I)V");
    uint16_t mRafSeek = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "seek", "(J)V");
    uint16_t mRafRdI = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "readInt", "()I");
    uint16_t mRafSetL = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "setLength", "(J)V");
    uint16_t mRafLen = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "length", "()J");
    uint16_t mRafCl = cw.addMember(CP_Methodref, "java/io/RandomAccessFile", "close", "()V");
    uint16_t mFileInit = cw.addMember(CP_Methodref, "java/io/File", "<init>", "(Ljava/lang/String;)V");
    uint16_t mFileMkdirs = cw.addMember(CP_Methodref, "java/io/File", "mkdirs", "()Z");
    uint16_t mFileCnf = cw.addMember(CP_Methodref, "java/io/File", "createNewFile", "()Z");
    uint16_t mFileDel = cw.addMember(CP_Methodref, "java/io/File", "delete", "()Z");
    uint16_t mFosInit = cw.addMember(CP_Methodref, "java/io/FileOutputStream", "<init>", "(Ljava/lang/String;)V");
    uint16_t mFisInit = cw.addMember(CP_Methodref, "java/io/FileInputStream", "<init>", "(Ljava/lang/String;)V");
    uint16_t mZosInit = cw.addMember(CP_Methodref, "java/util/zip/ZipOutputStream", "<init>", "(Ljava/io/OutputStream;)V");
    uint16_t mZosPut = cw.addMember(CP_Methodref, "java/util/zip/ZipOutputStream", "putNextEntry", "(Ljava/util/zip/ZipEntry;)V");
    uint16_t mZosWr = cw.addMember(CP_Methodref, "java/util/zip/ZipOutputStream", "write", "([B)V");
    uint16_t mZosCe = cw.addMember(CP_Methodref, "java/util/zip/ZipOutputStream", "closeEntry", "()V");
    uint16_t mZosCl = cw.addMember(CP_Methodref, "java/util/zip/ZipOutputStream", "close", "()V");
    uint16_t mZeInit = cw.addMember(CP_Methodref, "java/util/zip/ZipEntry", "<init>", "(Ljava/lang/String;)V");
    uint16_t mZeName = cw.addMember(CP_Methodref, "java/util/zip/ZipEntry", "getName", "()Ljava/lang/String;");
    uint16_t mZisInit = cw.addMember(CP_Methodref, "java/util/zip/ZipInputStream", "<init>", "(Ljava/io/InputStream;)V");
    uint16_t mZisNext = cw.addMember(CP_Methodref, "java/util/zip/ZipInputStream", "getNextEntry", "()Ljava/util/zip/ZipEntry;");
    uint16_t mZisRd = cw.addMember(CP_Methodref, "java/util/zip/ZipInputStream", "read", "([B)I");
    uint16_t mZisCl = cw.addMember(CP_Methodref, "java/util/zip/ZipInputStream", "close", "()V");
    uint16_t mZfInit = cw.addMember(CP_Methodref, "java/util/zip/ZipFile", "<init>", "(Ljava/lang/String;)V");
    uint16_t mZfSize = cw.addMember(CP_Methodref, "java/util/zip/ZipFile", "size", "()I");
    uint16_t mZfCl = cw.addMember(CP_Methodref, "java/util/zip/ZipFile", "close", "()V");
    uint16_t mDefInit = cw.addMember(CP_Methodref, "java/util/zip/Deflater", "<init>", "()V");
    uint16_t mDefSet = cw.addMember(CP_Methodref, "java/util/zip/Deflater", "setInput", "([B)V");
    uint16_t mDefFin = cw.addMember(CP_Methodref, "java/util/zip/Deflater", "finish", "()V");
    uint16_t mDefDef = cw.addMember(CP_Methodref, "java/util/zip/Deflater", "deflate", "([B)I");
    uint16_t mInfInit = cw.addMember(CP_Methodref, "java/util/zip/Inflater", "<init>", "()V");
    uint16_t mInfSet = cw.addMember(CP_Methodref, "java/util/zip/Inflater", "setInput", "([BII)V");
    uint16_t mInfInf = cw.addMember(CP_Methodref, "java/util/zip/Inflater", "inflate", "([B)I");
    uint16_t mPathOf = cw.addMember(CP_Methodref, "java/nio/file/Path", "of", "(Ljava/lang/String;[Ljava/lang/String;)Ljava/nio/file/Path;");
    uint16_t mFcOpen = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "open", "(Ljava/nio/file/Path;[Ljava/nio/file/OpenOption;)Ljava/nio/channels/FileChannel;");
    uint16_t mFcWr = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "write", "(Ljava/nio/ByteBuffer;)I");
    uint16_t mFcRd = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "read", "(Ljava/nio/ByteBuffer;)I");
    uint16_t mFcPos = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "position", "(J)Ljava/nio/channels/FileChannel;");
    uint16_t mFcSize = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "size", "()J");
    uint16_t mFcXfer = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "transferTo", "(JJLjava/nio/channels/WritableByteChannel;)J");
    uint16_t mFcCl = cw.addMember(CP_Methodref, "java/nio/channels/FileChannel", "close", "()V");
    uint16_t mBbAlloc = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "allocate", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbFlip = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "flip", "()Ljava/nio/ByteBuffer;");
    uint16_t mBbPos = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "position", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbSlice = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "slice", "()Ljava/nio/ByteBuffer;");
    uint16_t mBbPutI = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putInt", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbGetI = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getInt", "()I");
    uint16_t mBbAsInt = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "asIntBuffer", "()Ljava/nio/IntBuffer;");
    uint16_t mIbPut = cw.addMember(CP_Methodref, "java/nio/IntBuffer", "put", "(II)Ljava/nio/IntBuffer;");
    uint16_t mIbGet = cw.addMember(CP_Methodref, "java/nio/IntBuffer", "get", "(I)I");
    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "()[B");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sUtf = cw.addString("hello-UTF"), sRw = cw.addString("rw"), sRaf = cw.addString(rafPath);
    uint16_t sSubDir = cw.addString(workDir + "/sub/nest"), sSubFile = cw.addString(workDir + "/sub/nest/f.txt");
    uint16_t sZip = cw.addString(zipPath), sEn1 = cw.addString("a.txt"), sEn2 = cw.addString("b.txt");
    uint16_t sPayload = cw.addString("rivr zip payload rivr zip payload!");
    uint16_t sFc1 = cw.addString(fc1Path), sFc2 = cw.addString(fc2Path);
    uint16_t kInt = cw.addInt(0x12345678);
    uint16_t kLng = cw.addLong(0x0102030405060708LL);
    uint16_t kDbl = cw.addDouble(3.25);
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0

      // 1) DataOutputStream -> DataInputStream round-trip (+30)
      c.op2(0xbb, cBaos);
      c.put({0x59});
      c.op2(0xb7, mBaosInit);
      c.put({0x4c});  // loc 1 = baos
      c.op2(0xbb, cDos);
      c.put({0x59, 0x2b});
      c.op2(0xb7, mDosInit);
      c.put({0x4d});  // loc 2 = dos
      c.put({0x2c, 0x04});
      c.op2(0xb6, mDosBool);
      c.put({0x2c, 0x10, (uint8_t)-42});
      c.op2(0xb6, mDosByte);
      c.put({0x2c, 0x11, 0xfb, 0x2e});  // -1234
      c.op2(0xb6, mDosShort);
      c.put({0x2c});
      c.op2(0x13, kInt);
      c.op2(0xb6, mDosInt);
      c.put({0x2c});
      c.op2(0x14, kLng);
      c.op2(0xb6, mDosLong);
      c.put({0x2c});
      c.op2(0x14, kDbl);
      c.op2(0xb6, mDosDbl);
      c.put({0x2c});
      c.op2(0x13, sUtf);
      c.op2(0xb6, mDosUtf);

      c.op2(0xbb, cDis);
      c.put({0x59});
      c.op2(0xbb, cBais);
      c.put({0x59, 0x2b});
      c.op2(0xb6, mBaosArr);
      c.op2(0xb7, mBaisInit);
      c.op2(0xb7, mDisInit);
      c.put({0x4e});  // loc 3 = dis
      c.put({0x2d});
      c.op2(0xb6, mDisBool);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5
      c.put({0x2d});
      c.op2(0xb6, mDisByte);
      c.put({0x10, (uint8_t)-42, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x2d});
      c.op2(0xb6, mDisShort);
      c.put({0x11, 0xfb, 0x2e, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x2d});
      c.op2(0xb6, mDisInt);
      c.op2(0x13, kInt);
      c.put({0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x2d});
      c.op2(0xb6, mDisLong);
      c.op2(0x14, kLng);
      c.put({0x94, 0x9a, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x2d});
      c.op2(0xb6, mDisDbl);
      c.op2(0x14, kDbl);
      c.put({0x97, 0x9a, 0x00, 0x07, 0x1a, 0x05, 0x60, 0x3b});  // +2
      c.put({0x2d});
      c.op2(0xb6, mDisUtf);
      c.op2(0x13, sUtf);
      c.op2(0xb6, mStrEq);
      c.put({0x06, 0x68, 0x1a, 0x60, 0x3b});  // +3 -> 30

      // 2) StringWriter/Reader, CharArrayWriter/Reader, Pushback, Pipe (+20 -> 50)
      c.op2(0xbb, cSw);
      c.put({0x59});
      c.op2(0xb7, mSwInit);
      c.put({0x59});
      c.op2(0x13, sUtf);
      c.op2(0xb6, mSwWr);
      c.op2(0xb6, mSwStr);
      c.put({0x3a, 4});
      c.op2(0xbb, cSr);
      c.put({0x59, 0x19, 4});
      c.op2(0xb7, mSrInit);
      c.op2(0xb6, mSrRd);
      c.put({0x10, 'h', 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      c.op2(0xbb, cCaw);
      c.put({0x59});
      c.op2(0xb7, mCawInit);
      c.put({0x59});
      c.op2(0x13, sUtf);
      c.op2(0xb6, mCawWr);
      c.op2(0xb6, mCawArr);
      c.put({0x3a, 4});
      c.op2(0xbb, cCar);
      c.put({0x59, 0x19, 4});
      c.op2(0xb7, mCarInit);
      c.op2(0xb6, mCarRd);
      c.put({0x10, 'h', 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      c.op2(0xbb, cPbis);
      c.put({0x59});
      c.op2(0xbb, cBais);
      c.put({0x59});
      c.op2(0x13, sUtf);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mBaisInit);
      c.op2(0xb7, mPbInit);
      c.put({0x3a, 4, 0x19, 4});
      c.op2(0xb6, mPbRd);  // 'h'
      c.put({0x36, 7, 0x19, 4, 0x15, 7});
      c.op2(0xb6, mPbUnr);
      c.put({0x19, 4});
      c.op2(0xb6, mPbRd);
      c.put({0x10, 'h', 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      c.op2(0xbb, cPis);
      c.put({0x59});
      c.op2(0xb7, mPisInit);
      c.put({0x3a, 4});
      c.op2(0xbb, cPos);
      c.put({0x59, 0x19, 4});
      c.op2(0xb7, mPosInit);
      c.put({0x59, 0x10, 77});
      c.op2(0xb6, mPosWr);
      c.op2(0xb6, mPosCl);
      c.put({0x19, 4});
      c.op2(0xb6, mPisRd);
      c.put({0x10, 77, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      // 3) RandomAccessFile + File mkdirs/createNewFile/delete (+15 -> 65)
      c.op2(0xbb, cRaf);
      c.put({0x59});
      c.op2(0x13, sRaf);
      c.op2(0x13, sRw);
      c.op2(0xb7, mRafInit);
      c.put({0x3a, 4});
      c.put({0x19, 4});
      c.op2(0x13, kInt);
      c.op2(0xb6, mRafWrI);
      c.put({0x19, 4, 0x09});
      c.op2(0xb6, mRafSeek);
      c.put({0x19, 4});
      c.op2(0xb6, mRafRdI);
      c.op2(0x13, kInt);
      c.put({0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x19, 4, 0x10, 16, 0x85});
      c.op2(0xb6, mRafSetL);
      c.put({0x19, 4});
      c.op2(0xb6, mRafLen);
      c.put({0x88, 0x10, 16, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x19, 4});
      c.op2(0xb6, mRafCl);

      c.op2(0xbb, cFile);
      c.put({0x59});
      c.op2(0x13, sSubDir);
      c.op2(0xb7, mFileInit);
      c.op2(0xb6, mFileMkdirs);
      c.put({0x57});
      c.op2(0xbb, cFile);
      c.put({0x59});
      c.op2(0x13, sSubFile);
      c.op2(0xb7, mFileInit);
      c.put({0x59});
      c.op2(0xb6, mFileCnf);
      c.put({0x57});
      c.op2(0xb6, mFileDel);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      // 4) ZipOutputStream -> ZipInputStream & ZipFile + Deflater/Inflater (+25 -> 90)
      c.op2(0xbb, cZos);
      c.put({0x59});
      c.op2(0xbb, cFos);
      c.put({0x59});
      c.op2(0x13, sZip);
      c.op2(0xb7, mFosInit);
      c.op2(0xb7, mZosInit);
      c.put({0x3a, 5});
      c.put({0x19, 5});
      c.op2(0xbb, cZe);
      c.put({0x59});
      c.op2(0x13, sEn1);
      c.op2(0xb7, mZeInit);
      c.op2(0xb6, mZosPut);
      c.put({0x19, 5});
      c.op2(0x13, sPayload);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mZosWr);
      c.put({0x19, 5});
      c.op2(0xb6, mZosCe);
      c.put({0x19, 5});
      c.op2(0xbb, cZe);
      c.put({0x59});
      c.op2(0x13, sEn2);
      c.op2(0xb7, mZeInit);
      c.op2(0xb6, mZosPut);
      c.put({0x19, 5});
      c.op2(0x13, sUtf);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mZosWr);
      c.put({0x19, 5});
      c.op2(0xb6, mZosCl);

      c.op2(0xbb, cZis);
      c.put({0x59});
      c.op2(0xbb, cFis);
      c.put({0x59});
      c.op2(0x13, sZip);
      c.op2(0xb7, mFisInit);
      c.op2(0xb7, mZisInit);
      c.put({0x3a, 5});
      c.put({0x19, 5});
      c.op2(0xb6, mZisNext);
      c.op2(0xb6, mZeName);
      c.op2(0x13, sEn1);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5
      c.put({0x19, 5, 0x10, 64, 0xbc, 8});
      c.op2(0xb6, mZisRd);
      c.put({0x10, 34, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // len("rivr zip payload rivr zip payload!") == 34 -> +5
      c.put({0x19, 5});
      c.op2(0xb6, mZisCl);

      c.op2(0xbb, cZf);
      c.put({0x59});
      c.op2(0x13, sZip);
      c.op2(0xb7, mZfInit);
      c.put({0x59});
      c.op2(0xb6, mZfSize);
      c.put({0x05, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // size == 2 -> +5
      c.op2(0xb6, mZfCl);

      // Deflater/Inflater zlib round-trip -> +10
      c.op2(0xbb, cDef);
      c.put({0x59});
      c.op2(0xb7, mDefInit);
      c.put({0x3a, 5, 0x19, 5});
      c.op2(0x13, sPayload);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mDefSet);
      c.put({0x19, 5});
      c.op2(0xb6, mDefFin);
      c.put({0x10, 120, 0xbc, 8, 0x3a, 6, 0x19, 5, 0x19, 6});
      c.op2(0xb6, mDefDef);
      c.put({0x36, 7});  // loc 7 = compLen
      c.op2(0xbb, cInf);
      c.put({0x59});
      c.op2(0xb7, mInfInit);
      c.put({0x59, 0x19, 6, 0x03, 0x15, 7});
      c.op2(0xb6, mInfSet);
      c.put({0x10, 120, 0xbc, 8});
      c.op2(0xb6, mInfInf);
      c.put({0x10, 34, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // 5) ByteBuffer slice/asIntBuffer + FileChannel write/read/transferTo (+20 -> 110)
      c.put({0x10, 16});
      c.op2(0xb8, mBbAlloc);
      c.put({0x3a, 5, 0x19, 5, 0x07});  // position(4)
      c.op2(0xb6, mBbPos);
      c.op2(0xb6, mBbSlice);
      c.put({0x59});
      c.op2(0xb6, mBbAsInt);
      c.put({0x59, 0x03, 0x10, 99});
      c.op2(0xb6, mIbPut);
      c.put({0x57, 0x03});
      c.op2(0xb6, mIbGet);  // 99
      c.put({0x5f});
      c.op2(0xb6, mBbGetI);  // also 99 from shared slice!
      c.put({0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // FileChannel write + transferTo
      c.op2(0x13, sFc1);
      c.put({0x03});
      c.op2(0xbd, cw.addClass("java/lang/String"));
      c.op2(0xb8, mPathOf);
      c.put({0x07});
      c.op2(0xbd, cOo);
      c.put({0x59, 0x03});
      c.op2(0xb2, fOoRd);
      c.put({0x53, 0x59, 0x04});
      c.op2(0xb2, fOoWr);
      c.put({0x53, 0x59, 0x05});
      c.op2(0xb2, fOoCr);
      c.put({0x53, 0x59, 0x06});
      c.op2(0xb2, fOoTr);
      c.put({0x53});
      c.op2(0xb8, mFcOpen);
      c.put({0x3a, 5});
      c.put({0x10, 8});
      c.op2(0xb8, mBbAlloc);
      c.put({0x59, 0x10, 42});
      c.op2(0xb6, mBbPutI);
      c.put({0x57, 0x59, 0x10, 84});
      c.op2(0xb6, mBbPutI);
      c.put({0x57, 0x59});
      c.op2(0xb6, mBbFlip);
      c.put({0x57, 0x19, 5, 0x5f});
      c.op2(0xb6, mFcWr);
      c.put({0x57, 0x19, 5, 0x09});
      c.op2(0xb6, mFcPos);
      c.put({0x57});
      // Open fc2 and transferTo
      c.op2(0x13, sFc2);
      c.put({0x03});
      c.op2(0xbd, cw.addClass("java/lang/String"));
      c.op2(0xb8, mPathOf);
      c.put({0x07});
      c.op2(0xbd, cOo);
      c.put({0x59, 0x03});
      c.op2(0xb2, fOoRd);
      c.put({0x53, 0x59, 0x04});
      c.op2(0xb2, fOoWr);
      c.put({0x53, 0x59, 0x05});
      c.op2(0xb2, fOoCr);
      c.put({0x53, 0x59, 0x06});
      c.op2(0xb2, fOoTr);
      c.put({0x53});
      c.op2(0xb8, mFcOpen);
      c.put({0x3a, 6, 0x19, 5, 0x09, 0x19, 5});
      c.op2(0xb6, mFcSize);
      c.put({0x19, 6});
      c.op2(0xb6, mFcXfer);
      c.put({0x88, 0x10, 8, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x19, 6, 0x09});
      c.op2(0xb6, mFcPos);
      c.put({0x57, 0x10, 8});
      c.op2(0xb8, mBbAlloc);
      c.put({0x59, 0x19, 6, 0x5f});
      c.op2(0xb6, mFcRd);
      c.put({0x57, 0x59});
      c.op2(0xb6, mBbFlip);
      c.put({0x57});
      c.op2(0xb6, mBbGetI);
      c.put({0x10, 42, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5 -> 110
      c.put({0x19, 5});
      c.op2(0xb6, mFcCl);
      c.put({0x19, 6});
      c.op2(0xb6, mFcCl);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 12, 9, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL IoZipNioTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("IoZipNioTest"), "run", "()I", 110))
      return 1;
    unlink(rafPath.c_str());
    unlink(zipPath.c_str());
    unlink(fc1Path.c_str());
    unlink(fc2Path.c_str());
    rmdir((workDir + "/sub/nest").c_str());
    rmdir((workDir + "/sub").c_str());
    rmdir(workDir.c_str());
    gHeap.freeAll();
  }

  // R5. Dynamic Proxy.newProxyInstance (BOTH interp & JIT, with concrete sibling class testing CHA guard!)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    // Interface Calc { int add(int a, int b); String tag(String s); }
    ClassWriter cwIf("Calc", "java/lang/Object", 0x0601);
    cwIf.addMethod(0x0401, "add", "(II)I", 0, 0, {});
    cwIf.addMethod(0x0401, "tag", "(Ljava/lang/String;)Ljava/lang/String;", 0, 0, {});
    auto ifB = cwIf.finish();

    // Concrete RealCalc implements Calc { add(a,b)=a+b; tag(s)=s; }
    ClassWriter cwReal("RealCalc");
    cwReal.addInterface("Calc");
    uint16_t mObjInitR = cwReal.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mObjInitR);
      c.put({0xb1});
      cwReal.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x1b, 0x1c, 0x60, 0xac});
      cwReal.addMethod(0x0001, "add", "(II)I", 2, 3, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2b, 0xb0});
      cwReal.addMethod(0x0001, "tag", "(Ljava/lang/String;)Ljava/lang/String;", 2, 2, std::move(c.b));
    }
    auto realB = cwReal.finish();

    // MyHandler implements InvocationHandler:
    //   if method.getName().equals("add") -> Integer.valueOf(((Integer)args[0])*10 + ((Integer)args[1]))
    //   else -> "proxy:".concat((String)args[0])
    ClassWriter cwH("MyHandler");
    cwH.addInterface("java/lang/reflect/InvocationHandler");
    uint16_t mObjInitH = cwH.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    uint16_t mMName = cwH.addMember(CP_Methodref, "java/lang/reflect/Method", "getName", "()Ljava/lang/String;");
    uint16_t mStrEqH = cwH.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mStrCat = cwH.addMember(CP_Methodref, "java/lang/String", "concat", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mBoxI = cwH.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cwH.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t cInt = cwH.addClass("java/lang/Integer"), cStrH = cwH.addClass("java/lang/String");
    uint16_t sAdd = cwH.addString("add"), sPre = cwH.addString("proxy:");
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mObjInitH);
      c.put({0xb1});
      cwH.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x2c});
      c.op2(0xb6, mMName);
      c.op2(0x13, sAdd);
      c.op2(0xb6, mStrEqH);
      size_t brNotAdd = c.br(0x99);
      c.put({0x2d, 0x03, 0x32});
      c.op2(0xc0, cInt);
      c.op2(0xb6, mUnboxI);
      c.put({0x10, 10, 0x68, 0x2d, 0x04, 0x32});
      c.op2(0xc0, cInt);
      c.op2(0xb6, mUnboxI);
      c.put({0x60});
      c.op2(0xb8, mBoxI);
      c.put({0xb0});
      c.patchBr(brNotAdd, c.b.size());
      c.op2(0x13, sPre);
      c.put({0x2d, 0x03, 0x32});
      c.op2(0xc0, cStrH);
      c.op2(0xb6, mStrCat);
      c.put({0xb0});
      cwH.addMethod(0x0001, "invoke", "(Ljava/lang/Object;Ljava/lang/reflect/Method;[Ljava/lang/Object;)Ljava/lang/Object;", 6, 4, std::move(c.b));
    }
    auto hB = cwH.finish();

    // ProxyTest: callCalc(RealCalc) == 7, callCalc(proxy) == 34, proxy.tag("ok").equals("proxy:ok") (+10), isProxyClass (+10), getInvocationHandler == h (+10) -> 71
    ClassWriter cw("ProxyTest");
    uint16_t cCalc = cw.addClass("Calc"), cReal = cw.addClass("RealCalc"), cH = cw.addClass("MyHandler"), cCls = cw.addClass("java/lang/Class");
    uint16_t mRealInit = cw.addMember(CP_Methodref, "RealCalc", "<init>", "()V");
    uint16_t mHInit = cw.addMember(CP_Methodref, "MyHandler", "<init>", "()V");
    uint16_t mCallCalc = cw.addMember(CP_Methodref, "ProxyTest", "callCalc", "(LCalc;)I");
    uint16_t mAdd = cw.addMember(CP_InterfaceMethodref, "Calc", "add", "(II)I");
    uint16_t mTag = cw.addMember(CP_InterfaceMethodref, "Calc", "tag", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mNewProxy = cw.addMember(CP_Methodref, "java/lang/reflect/Proxy", "newProxyInstance",
                                      "(Ljava/lang/ClassLoader;[Ljava/lang/Class;Ljava/lang/reflect/InvocationHandler;)Ljava/lang/Object;");
    uint16_t mIsProxy = cw.addMember(CP_Methodref, "java/lang/reflect/Proxy", "isProxyClass", "(Ljava/lang/Class;)Z");
    uint16_t mGetH = cw.addMember(CP_Methodref, "java/lang/reflect/Proxy", "getInvocationHandler", "(Ljava/lang/Object;)Ljava/lang/reflect/InvocationHandler;");
    uint16_t mGetCls = cw.addMember(CP_Methodref, "java/lang/Object", "getClass", "()Ljava/lang/Class;");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sOk = cw.addString("ok"), sProxyOk = cw.addString("proxy:ok");
    {
      ByteBuf c;
      c.put({0x2a, 0x06, 0x07});  // c.add(3, 4)
      c.op2(0xb9, mAdd);
      c.put({3, 0, 0xac});
      cw.addMethod(0x0009, "callCalc", "(LCalc;)I", 4, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x03, 0x3b});
      // RealCalc -> 7
      c.op2(0xbb, cReal);
      c.put({0x59});
      c.op2(0xb7, mRealInit);
      c.op2(0xb8, mCallCalc);
      c.put({0x1a, 0x60, 0x3b});
      // Handler + Proxy -> 34
      c.op2(0xbb, cH);
      c.put({0x59});
      c.op2(0xb7, mHInit);
      c.put({0x4c});  // loc 1 = handler
      c.put({0x01, 0x04});
      c.op2(0xbd, cCls);
      c.put({0x59, 0x03});
      c.op2(0x13, cCalc);
      c.put({0x53, 0x2b});
      c.op2(0xb8, mNewProxy);
      c.op2(0xc0, cCalc);
      c.put({0x4d, 0x2c});  // loc 2 = proxy
      c.op2(0xb8, mCallCalc);
      c.put({0x1a, 0x60, 0x3b});  // 7 + 34 = 41
      // proxy.tag("ok").equals("proxy:ok") -> +10 (51)
      c.put({0x2c});
      c.op2(0x13, sOk);
      c.op2(0xb9, mTag);
      c.put({2, 0});
      c.op2(0x13, sProxyOk);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      // Proxy.isProxyClass(proxy.getClass()) -> +10 (61)
      c.put({0x2c});
      c.op2(0xb6, mGetCls);
      c.op2(0xb8, mIsProxy);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      // Proxy.getInvocationHandler(proxy) == handler -> +10 (71)
      c.put({0x2c});
      c.op2(0xb8, mGetH);
      c.put({0x2b, 0xa6, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 8, 4, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(ifB.data(), ifB.size()) || !rt.loadBytes(realB.data(), realB.size()) ||
        !rt.loadBytes(hB.data(), hB.size()) || !rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL ProxyTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("ProxyTest"), "run", "()I", 71))
      return 1;
    gHeap.freeAll();
  }

  // R6. ThreadLocal & InheritableThreadLocal across pthreads + WeakReference & SoftReference cleared by System.gc()
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    // WeakRefTest (runs in single-threaded mode first so System.gc() runs deterministically in both interp & JIT!)
    ClassWriter cwW("WeakRefTest");
    uint16_t cObj = cwW.addClass("java/lang/Object");
    uint16_t mObjInit = cwW.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    uint16_t cWr = cwW.addClass("java/lang/ref/WeakReference"), cSr = cwW.addClass("java/lang/ref/SoftReference");
    uint16_t mWrInit = cwW.addMember(CP_Methodref, "java/lang/ref/WeakReference", "<init>", "(Ljava/lang/Object;)V");
    uint16_t mWrGet = cwW.addMember(CP_Methodref, "java/lang/ref/WeakReference", "get", "()Ljava/lang/Object;");
    uint16_t mSrInit = cwW.addMember(CP_Methodref, "java/lang/ref/SoftReference", "<init>", "(Ljava/lang/Object;)V");
    uint16_t mSrGet = cwW.addMember(CP_Methodref, "java/lang/ref/SoftReference", "get", "()Ljava/lang/Object;");
    uint16_t mGc = cwW.addMember(CP_Methodref, "java/lang/System", "gc", "()V");
    uint16_t mMakeWr = cwW.addMember(CP_Methodref, "WeakRefTest", "makeDeadWeak", "()Ljava/lang/ref/WeakReference;");
    uint16_t mMakeSr = cwW.addMember(CP_Methodref, "WeakRefTest", "makeDeadSoft", "()Ljava/lang/ref/SoftReference;");
    {
      // Helper allocates object in its own frame so no C/JIT stack residue holds a pointer to it after returning!
      ByteBuf c;
      c.op2(0xbb, cWr);
      c.put({0x59});
      c.op2(0xbb, cObj);
      c.put({0x59});
      c.op2(0xb7, mObjInit);
      c.op2(0xb7, mWrInit);
      c.put({0xb0});
      cwW.addMethod(0x0009, "makeDeadWeak", "()Ljava/lang/ref/WeakReference;", 4, 0, std::move(c.b));
    }
    {
      ByteBuf c;
      c.op2(0xbb, cSr);
      c.put({0x59});
      c.op2(0xbb, cObj);
      c.put({0x59});
      c.op2(0xb7, mObjInit);
      c.op2(0xb7, mSrInit);
      c.put({0xb0});
      cwW.addMethod(0x0009, "makeDeadSoft", "()Ljava/lang/ref/SoftReference;", 4, 0, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      // Strongly held object survives GC (+10)
      c.op2(0xbb, cObj);
      c.put({0x59});
      c.op2(0xb7, mObjInit);
      c.put({0x4c});  // loc 1 = strong obj
      c.op2(0xbb, cWr);
      c.put({0x59, 0x2b});
      c.op2(0xb7, mWrInit);
      c.put({0x4d});  // loc 2 = strongWr
      // Unreachable objects wrapped in WeakReference and SoftReference
      c.op2(0xb8, mMakeWr);
      c.put({0x4e});  // loc 3 = deadWr
      c.op2(0xb8, mMakeSr);
      c.put({0x3a, 4});  // loc 4 = deadSr
      c.op2(0xb8, mGc);
      // strongWr.get() == loc 1 -> +10
      c.put({0x2c});
      c.op2(0xb6, mWrGet);
      c.put({0x2b, 0xa6, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      // deadWr.get() == null -> +10
      c.put({0x2d});
      c.op2(0xb6, mWrGet);
      c.put({0xc7, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      // deadSr.get() == null -> +10 (total 30)
      c.put({0x19, 4});
      c.op2(0xb6, mSrGet);
      c.put({0xc7, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x1a, 0xac});
      cwW.addMethod(0x0009, "run", "()I", 6, 5, std::move(c.b));
    }
    // ThreadLocalTest across multiple pthreads
    ClassWriter cwTl("TlTest");
    cwTl.addInterface("java/lang/Runnable");
    cwTl.addField(0x0009, "tl", "Ljava/lang/ThreadLocal;");
    cwTl.addField(0x0009, "itl", "Ljava/lang/InheritableThreadLocal;");
    cwTl.addField(0x0009, "sum", "Ljava/util/concurrent/atomic/AtomicInteger;");
    cwTl.addField(0x0001, "id", "I");
    uint16_t fTl = cwTl.addMember(CP_Fieldref, "TlTest", "tl", "Ljava/lang/ThreadLocal;");
    uint16_t fItl = cwTl.addMember(CP_Fieldref, "TlTest", "itl", "Ljava/lang/InheritableThreadLocal;");
    uint16_t fSum = cwTl.addMember(CP_Fieldref, "TlTest", "sum", "Ljava/util/concurrent/atomic/AtomicInteger;");
    uint16_t fId = cwTl.addMember(CP_Fieldref, "TlTest", "id", "I");
    uint16_t mObjInitT = cwTl.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    uint16_t mLmf = cwTl.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                   "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;"
                                   "Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)"
                                   "Ljava/lang/invoke/CallSite;");
    uint16_t mhLmf = cwTl.addMethodHandle(6, mLmf);
    uint16_t mhSup = cwTl.addMethodHandle(6, cwTl.addMember(CP_Methodref, "TlTest", "initVal", "()Ljava/lang/Integer;"));
    uint16_t bsmSup = cwTl.addBootstrapMethod(mhLmf, {cwTl.addMethodType("()Ljava/lang/Object;"), mhSup, cwTl.addMethodType("()Ljava/lang/Integer;")});
    uint16_t idSup = cwTl.addInvokeDynamic(bsmSup, "get", "()Ljava/util/function/Supplier;");
    uint16_t mTlWith = cwTl.addMember(CP_Methodref, "java/lang/ThreadLocal", "withInitial", "(Ljava/util/function/Supplier;)Ljava/lang/ThreadLocal;");
    uint16_t mTlGet = cwTl.addMember(CP_Methodref, "java/lang/ThreadLocal", "get", "()Ljava/lang/Object;");
    uint16_t mTlSet = cwTl.addMember(CP_Methodref, "java/lang/ThreadLocal", "set", "(Ljava/lang/Object;)V");
    uint16_t mTlRem = cwTl.addMember(CP_Methodref, "java/lang/ThreadLocal", "remove", "()V");
    uint16_t cItl = cwTl.addClass("java/lang/InheritableThreadLocal");
    uint16_t mItlInit = cwTl.addMember(CP_Methodref, "java/lang/InheritableThreadLocal", "<init>", "()V");
    uint16_t cAi = cwTl.addClass("java/util/concurrent/atomic/AtomicInteger");
    uint16_t mAiInit = cwTl.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "<init>", "(I)V");
    uint16_t mAiAdd = cwTl.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "addAndGet", "(I)I");
    uint16_t mAiGet = cwTl.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicInteger", "get", "()I");
    uint16_t cTh = cwTl.addClass("java/lang/Thread");
    uint16_t mThInit = cwTl.addMember(CP_Methodref, "java/lang/Thread", "<init>", "(Ljava/lang/Runnable;)V");
    uint16_t mThStart = cwTl.addMember(CP_Methodref, "java/lang/Thread", "start", "()V");
    uint16_t mThJoin = cwTl.addMember(CP_Methodref, "java/lang/Thread", "join", "()V");
    uint16_t cSelf = cwTl.addClass("TlTest");
    uint16_t mSelfInit = cwTl.addMember(CP_Methodref, "TlTest", "<init>", "(I)V");
    uint16_t mBoxI = cwTl.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cwTl.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t cInt = cwTl.addClass("java/lang/Integer");
    uint16_t mStrEq = cwTl.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sParent = cwTl.addString("parent"), sChild = cwTl.addString("child");
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mObjInitT);
      c.put({0x2a, 0x1b});
      c.op2(0xb5, fId);
      c.put({0xb1});
      cwTl.addMethod(0x0001, "<init>", "(I)V", 2, 2, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x10, 10});
      c.op2(0xb8, mBoxI);
      c.put({0xb0});
      cwTl.addMethod(0x0009, "initVal", "()Ljava/lang/Integer;", 2, 0, std::move(c.b));
    }
    {
      // Worker run(): reads tl.get()==10, sets tl to id, reads back, removes -> reads 10 again; checks itl.get().equals("parent") (+5), mutates itl to "child"; adds to sum
      ByteBuf c;
      c.op2(0xb2, fTl);
      c.op2(0xb6, mTlGet);
      c.op2(0xc0, cInt);
      c.op2(0xb6, mUnboxI);
      c.put({0x3c});  // loc 1 = 10
      c.op2(0xb2, fTl);
      c.put({0x2a});
      c.op2(0xb4, fId);
      c.op2(0xb8, mBoxI);
      c.op2(0xb6, mTlSet);
      c.op2(0xb2, fTl);
      c.op2(0xb6, mTlGet);
      c.op2(0xc0, cInt);
      c.op2(0xb6, mUnboxI);
      c.put({0x1b, 0x60, 0x3c});  // loc 1 += id
      c.op2(0xb2, fTl);
      c.op2(0xb6, mTlRem);
      c.op2(0xb2, fTl);
      c.op2(0xb6, mTlGet);
      c.op2(0xc0, cInt);
      c.op2(0xb6, mUnboxI);
      c.put({0x1b, 0x60, 0x3c});  // loc 1 += 10
      // Check inherited "parent" (+5) then overwrite with "child"
      c.op2(0xb2, fItl);
      c.op2(0xb6, mTlGet);
      c.op2(0x13, sParent);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1b, 0x60, 0x3c});
      c.op2(0xb2, fItl);
      c.op2(0x13, sChild);
      c.op2(0xb6, mTlSet);
      c.op2(0xb2, fSum);
      c.put({0x1b});
      c.op2(0xb6, mAiAdd);
      c.put({0x57, 0xb1});
      cwTl.addMethod(0x0001, "run", "()V", 4, 2, std::move(c.b));
    }
    {
      // test(): worker1(id=3) contributes 10+3+10+5=28, worker2(id=7) contributes 10+7+10+5=32, main's tl==99 & itl=="parent" (+10) -> 70
      ByteBuf c;
      c.op2(0xba, idSup);
      c.put({0, 0});
      c.op2(0xb8, mTlWith);
      c.op2(0xb3, fTl);
      c.op2(0xbb, cItl);
      c.put({0x59});
      c.op2(0xb7, mItlInit);
      c.op2(0xb3, fItl);
      c.op2(0xbb, cAi);
      c.put({0x59, 0x03});
      c.op2(0xb7, mAiInit);
      c.op2(0xb3, fSum);
      c.op2(0xb2, fTl);
      c.put({0x10, 99});
      c.op2(0xb8, mBoxI);
      c.op2(0xb6, mTlSet);
      c.op2(0xb2, fItl);
      c.op2(0x13, sParent);
      c.op2(0xb6, mTlSet);
      // Spawn 2 threads
      c.op2(0xbb, cTh);
      c.put({0x59});
      c.op2(0xbb, cSelf);
      c.put({0x59, 0x06});  // id = 3
      c.op2(0xb7, mSelfInit);
      c.op2(0xb7, mThInit);
      c.put({0x4b});
      c.op2(0xbb, cTh);
      c.put({0x59});
      c.op2(0xbb, cSelf);
      c.put({0x59, 0x10, 7});  // id = 7
      c.op2(0xb7, mSelfInit);
      c.op2(0xb7, mThInit);
      c.put({0x4c, 0x2a});
      c.op2(0xb6, mThStart);
      c.put({0x2b});
      c.op2(0xb6, mThStart);
      c.put({0x2a});
      c.op2(0xb6, mThJoin);
      c.put({0x2b});
      c.op2(0xb6, mThJoin);
      c.op2(0xb2, fSum);
      c.op2(0xb6, mAiGet);
      c.put({0x3d});  // loc 2 = 60
      c.op2(0xb2, fTl);
      c.op2(0xb6, mTlGet);
      c.op2(0xc0, cInt);
      c.op2(0xb6, mUnboxI);
      c.put({0x10, 99, 0xa0, 0x00, 0x07, 0x1c, 0x08, 0x60, 0x3d});  // +5
      c.op2(0xb2, fItl);
      c.op2(0xb6, mTlGet);
      c.op2(0x13, sParent);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1c, 0x60, 0x3d});  // +5 -> 70
      c.put({0x1c, 0xac});
      cwTl.addMethod(0x0009, "test", "()I", 6, 3, std::move(c.b));
    }
    auto wb = cwW.finish(), tb = cwTl.finish();
    if (!rt.loadBytes(wb.data(), wb.size()) || !rt.loadBytes(tb.data(), tb.size()))
      return fprintf(stderr, "FAIL WeakRef/TlTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    // Run WeakRefTest BEFORE multi-threaded TlTest so single-threaded System.gc() runs cleanly!
    if (!runInterpAndJit(rt, rt.findClass("WeakRefTest"), "run", "()I", 30))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("TlTest"), "test", "()I", 70))
      return 1;
    gThreadStates.clear();
    gHeap.freeAll();
  }

  // R7. Properties, ServiceLoader, MessageFormat, DecimalFormat, Locale, IdentityHashMap, EnumMap, EnumSet, Vector, Stack, Hashtable, Collections
  {
    std::string svcJar = "tmp/jvm_r2_svc.jar";
    mkdir("tmp", 0755);
    unlink(svcJar.c_str());

    ClassWriter cwSvcIf("MySvc", "java/lang/Object", 0x0601);
    cwSvcIf.addMethod(0x0401, "val", "()I", 0, 0, {});
    auto svcIfB = cwSvcIf.finish();

    ClassWriter cwSvcImpl("MySvcImpl");
    cwSvcImpl.addInterface("MySvc");
    uint16_t mObjS = cwSvcImpl.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mObjS);
      c.put({0xb1});
      cwSvcImpl.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x10, 15, 0xac});
      cwSvcImpl.addMethod(0x0001, "val", "()I", 2, 1, std::move(c.b));
    }
    auto svcImplB = cwSvcImpl.finish();
    std::string svcMeta = "MySvcImpl\n";
    if (!writeZipFile(svcJar, {{"MySvc.class", svcIfB, false},
                               {"MySvcImpl.class", svcImplB, false},
                               {"META-INF/services/MySvc", std::vector<uint8_t>(svcMeta.begin(), svcMeta.end()), false}}))
      return fprintf(stderr, "FAIL write svcJar\n"), 1;

    JvmRuntime rt;
    initRuntimeStreams(rt);
    rt.addClassPath(svcJar);
    auto colB = buildColorEnumClass();
    if (!rt.loadBytes(colB.data(), colB.size()))
      return fprintf(stderr, "FAIL Color load\n"), 1;

    ClassWriter cw("MiscStdlibTest");
    uint16_t cProps = cw.addClass("java/util/Properties"), cSw = cw.addClass("java/io/StringWriter"), cSr = cw.addClass("java/io/StringReader");
    uint16_t cSvc = cw.addClass("MySvc"), cColor = cw.addClass("Color");
    uint16_t cDf = cw.addClass("java/text/DecimalFormat"), cObj = cw.addClass("java/lang/Object"), cStr = cw.addClass("java/lang/String");
    uint16_t cIhm = cw.addClass("java/util/IdentityHashMap"), cEm = cw.addClass("java/util/EnumMap");
    uint16_t cVec = cw.addClass("java/util/Vector"), cStk = cw.addClass("java/util/Stack"), cHt = cw.addClass("java/util/Hashtable");
    uint16_t cAl = cw.addClass("java/util/ArrayList"), cHm = cw.addClass("java/util/HashMap");
    uint16_t fLocUs = cw.addMember(CP_Fieldref, "java/util/Locale", "US", "Ljava/util/Locale;");
    uint16_t fColRed = cw.addMember(CP_Fieldref, "Color", "RED", "LColor;");
    uint16_t fColGrn = cw.addMember(CP_Fieldref, "Color", "GREEN", "LColor;");
    uint16_t mPropInit = cw.addMember(CP_Methodref, "java/util/Properties", "<init>", "()V");
    uint16_t mPropSet = cw.addMember(CP_Methodref, "java/util/Properties", "setProperty", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/Object;");
    uint16_t mPropGet = cw.addMember(CP_Methodref, "java/util/Properties", "getProperty", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mPropStore = cw.addMember(CP_Methodref, "java/util/Properties", "store", "(Ljava/io/Writer;Ljava/lang/String;)V");
    uint16_t mPropLoad = cw.addMember(CP_Methodref, "java/util/Properties", "load", "(Ljava/io/Reader;)V");
    uint16_t mSwInit = cw.addMember(CP_Methodref, "java/io/StringWriter", "<init>", "()V");
    uint16_t mSwStr = cw.addMember(CP_Methodref, "java/io/StringWriter", "toString", "()Ljava/lang/String;");
    uint16_t mSrInit = cw.addMember(CP_Methodref, "java/io/StringReader", "<init>", "(Ljava/lang/String;)V");
    uint16_t mSlLoad = cw.addMember(CP_Methodref, "java/util/ServiceLoader", "load", "(Ljava/lang/Class;)Ljava/util/ServiceLoader;");
    uint16_t mSlFirst = cw.addMember(CP_Methodref, "java/util/ServiceLoader", "findFirst", "()Ljava/util/Optional;");
    uint16_t mOptGet = cw.addMember(CP_Methodref, "java/util/Optional", "get", "()Ljava/lang/Object;");
    uint16_t mSvcVal = cw.addMember(CP_InterfaceMethodref, "MySvc", "val", "()I");
    uint16_t mMfFmt = cw.addMember(CP_Methodref, "java/text/MessageFormat", "format", "(Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/String;");
    uint16_t mDfInit = cw.addMember(CP_Methodref, "java/text/DecimalFormat", "<init>", "(Ljava/lang/String;)V");
    uint16_t mDfFmt = cw.addMember(CP_Methodref, "java/text/DecimalFormat", "format", "(D)Ljava/lang/String;");
    uint16_t mLocTag = cw.addMember(CP_Methodref, "java/util/Locale", "toLanguageTag", "()Ljava/lang/String;");
    uint16_t mIhmInit = cw.addMember(CP_Methodref, "java/util/IdentityHashMap", "<init>", "()V");
    uint16_t mStrInit = cw.addMember(CP_Methodref, "java/lang/String", "<init>", "(Ljava/lang/String;)V");
    uint16_t mMapPut = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mMapSize = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "size", "()I");
    uint16_t mEmInit = cw.addMember(CP_Methodref, "java/util/EnumMap", "<init>", "(Ljava/lang/Class;)V");
    uint16_t mEsAll = cw.addMember(CP_Methodref, "java/util/EnumSet", "allOf", "(Ljava/lang/Class;)Ljava/util/EnumSet;");
    uint16_t mEsOf1 = cw.addMember(CP_Methodref, "java/util/EnumSet", "of", "(Ljava/lang/Enum;)Ljava/util/EnumSet;");
    uint16_t mEsComp = cw.addMember(CP_Methodref, "java/util/EnumSet", "complementOf", "(Ljava/util/EnumSet;)Ljava/util/EnumSet;");
    uint16_t mEsRange = cw.addMember(CP_Methodref, "java/util/EnumSet", "range", "(Ljava/lang/Enum;Ljava/lang/Enum;)Ljava/util/EnumSet;");
    uint16_t mSetSize = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "size", "()I");
    uint16_t mVecInit = cw.addMember(CP_Methodref, "java/util/Vector", "<init>", "()V");
    uint16_t mVecAdd = cw.addMember(CP_Methodref, "java/util/Vector", "addElement", "(Ljava/lang/Object;)V");
    uint16_t mVecSize = cw.addMember(CP_Methodref, "java/util/Vector", "size", "()I");
    uint16_t mStkInit = cw.addMember(CP_Methodref, "java/util/Stack", "<init>", "()V");
    uint16_t mStkPush = cw.addMember(CP_Methodref, "java/util/Stack", "push", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mStkPop = cw.addMember(CP_Methodref, "java/util/Stack", "pop", "()Ljava/lang/Object;");
    uint16_t mHtInit = cw.addMember(CP_Methodref, "java/util/Hashtable", "<init>", "()V");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mListGet = cw.addMember(CP_InterfaceMethodref, "java/util/List", "get", "(I)Ljava/lang/Object;");
    uint16_t mListSize = cw.addMember(CP_InterfaceMethodref, "java/util/List", "size", "()I");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t mColSyncL = cw.addMember(CP_Methodref, "java/util/Collections", "synchronizedList", "(Ljava/util/List;)Ljava/util/List;");
    uint16_t mColSyncM = cw.addMember(CP_Methodref, "java/util/Collections", "synchronizedMap", "(Ljava/util/Map;)Ljava/util/Map;");
    uint16_t mColRot = cw.addMember(CP_Methodref, "java/util/Collections", "rotate", "(Ljava/util/List;I)V");
    uint16_t mColFreq = cw.addMember(CP_Methodref, "java/util/Collections", "frequency", "(Ljava/util/Collection;Ljava/lang/Object;)I");
    uint16_t mColDisj = cw.addMember(CP_Methodref, "java/util/Collections", "disjoint", "(Ljava/util/Collection;Ljava/util/Collection;)Z");
    uint16_t mColNCop = cw.addMember(CP_Methodref, "java/util/Collections", "nCopies", "(ILjava/lang/Object;)Ljava/util/List;");
    uint16_t mColSing = cw.addMember(CP_Methodref, "java/util/Collections", "singleton", "(Ljava/lang/Object;)Ljava/util/Set;");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sKey = cw.addString("host"), sVal = cw.addString("rivr.dev"), sHdr = cw.addString("cfg");
    uint16_t sMfPat = cw.addString("Hi {0}, n={1,number,integer}!"), sBob = cw.addString("Bob"), sMfExp = cw.addString("Hi Bob, n=12,345!");
    uint16_t sDfPat = cw.addString("#,##0.00"), sDfExp = cw.addString("1,234.50"), sEnUs = cw.addString("en-US");
    uint16_t sA = cw.addString("A"), sB = cw.addString("B"), sC = cw.addString("C");
    uint16_t kD1234 = cw.addDouble(1234.5);
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0

      // 1) Properties store/load round-trip -> +10
      c.op2(0xbb, cProps);
      c.put({0x59});
      c.op2(0xb7, mPropInit);
      c.put({0x4c, 0x2b});
      c.op2(0x13, sKey);
      c.op2(0x13, sVal);
      c.op2(0xb6, mPropSet);
      c.put({0x57});
      c.op2(0xbb, cSw);
      c.put({0x59});
      c.op2(0xb7, mSwInit);
      c.put({0x4d, 0x2b, 0x2c});
      c.op2(0x13, sHdr);
      c.op2(0xb6, mPropStore);
      c.op2(0xbb, cProps);
      c.put({0x59});
      c.op2(0xb7, mPropInit);
      c.put({0x59});
      c.op2(0xbb, cSr);
      c.put({0x59, 0x2c});
      c.op2(0xb6, mSwStr);
      c.op2(0xb7, mSrInit);
      c.op2(0xb6, mPropLoad);
      c.op2(0x13, sKey);
      c.op2(0xb6, mPropGet);
      c.op2(0x13, sVal);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // 2) ServiceLoader.load(MySvc.class) -> +15 (25)
      c.op2(0x13, cSvc);
      c.op2(0xb8, mSlLoad);
      c.op2(0xb6, mSlFirst);
      c.op2(0xb6, mOptGet);
      c.op2(0xc0, cSvc);
      c.op2(0xb9, mSvcVal);
      c.put({1, 0, 0x1a, 0x60, 0x3b});

      // 3) MessageFormat + DecimalFormat + Locale -> +25 (50)
      c.op2(0x13, sMfPat);
      c.put({0x05});
      c.op2(0xbd, cObj);
      c.put({0x59, 0x03});
      c.op2(0x13, sBob);
      c.put({0x53, 0x59, 0x04, 0x11, 0x30, 0x39});  // 12345
      c.op2(0xb8, mBoxI);
      c.put({0x53});
      c.op2(0xb8, mMfFmt);
      c.op2(0x13, sMfExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      c.op2(0xbb, cDf);
      c.put({0x59});
      c.op2(0x13, sDfPat);
      c.op2(0xb7, mDfInit);
      c.op2(0x14, kD1234);
      c.op2(0xb6, mDfFmt);
      c.op2(0x13, sDfExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      c.op2(0xb2, fLocUs);
      c.op2(0xb6, mLocTag);
      c.op2(0x13, sEnUs);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      // 4) IdentityHashMap (2 distinct new String("A") keys -> size==2) + EnumMap + EnumSet -> +25 (75)
      c.op2(0xbb, cIhm);
      c.put({0x59});
      c.op2(0xb7, mIhmInit);
      c.put({0x59});
      c.op2(0xbb, cStr);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0xb7, mStrInit);
      c.op2(0x13, sB);
      c.op2(0xb9, mMapPut);
      c.put({3, 0, 0x57, 0x59});
      c.op2(0xbb, cStr);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0xb7, mStrInit);
      c.op2(0x13, sC);
      c.op2(0xb9, mMapPut);
      c.put({3, 0, 0x57});
      c.op2(0xb9, mMapSize);
      c.put({1, 0, 0x05, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      c.op2(0xbb, cEm);
      c.put({0x59});
      c.op2(0x13, cColor);
      c.op2(0xb7, mEmInit);
      c.put({0x59});
      c.op2(0xb2, fColRed);
      c.op2(0x13, sA);
      c.op2(0xb9, mMapPut);
      c.put({3, 0, 0x57});
      c.op2(0xb9, mMapSize);
      c.put({1, 0, 0x04, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      // EnumSet: allOf(3) + complementOf(of(RED))(2) + range(RED, GREEN)(2) == 7 -> +10
      c.op2(0x13, cColor);
      c.op2(0xb8, mEsAll);
      c.op2(0xb9, mSetSize);
      c.put({1, 0});
      c.op2(0xb2, fColRed);
      c.op2(0xb8, mEsOf1);
      c.op2(0xb8, mEsComp);
      c.op2(0xb9, mSetSize);
      c.put({1, 0, 0x60});
      c.op2(0xb2, fColRed);
      c.op2(0xb2, fColGrn);
      c.op2(0xb8, mEsRange);
      c.op2(0xb9, mSetSize);
      c.put({1, 0, 0x60, 0x10, 7, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // 5) Vector, Stack, Hashtable, Collections (synchronizedList/Map, rotate, frequency, disjoint, nCopies) -> +25 (100)
      c.op2(0xbb, cVec);
      c.put({0x59});
      c.op2(0xb7, mVecInit);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0xb6, mVecAdd);
      c.op2(0xb6, mVecSize);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      c.op2(0xbb, cStk);
      c.put({0x59});
      c.op2(0xb7, mStkInit);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0xb6, mStkPush);
      c.put({0x57, 0x59});
      c.op2(0x13, sB);
      c.op2(0xb6, mStkPush);
      c.put({0x57});
      c.op2(0xb6, mStkPop);
      c.op2(0x13, sB);
      c.op2(0xb6, mStrEq);
      c.put({0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      c.op2(0xbb, cHt);
      c.put({0x59});
      c.op2(0xb7, mHtInit);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0x13, sB);
      c.op2(0xb9, mMapPut);
      c.put({3, 0, 0x57});
      c.op2(0xb9, mMapSize);
      c.put({1, 0, 0x08, 0x68, 0x1a, 0x60, 0x3b});  // +5

      // synchronizedList + rotate + frequency + disjoint + nCopies + synchronizedMap -> +10
      c.op2(0xbb, cAl);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0xb6, mAlAdd);
      c.put({0x57, 0x59});
      c.op2(0x13, sB);
      c.op2(0xb6, mAlAdd);
      c.put({0x57, 0x59});
      c.op2(0x13, sA);
      c.op2(0xb6, mAlAdd);
      c.put({0x57});
      c.op2(0xb8, mColSyncL);
      c.put({0x4e, 0x2d, 0x04});  // rotate right by 1 -> [A, A, B]
      c.op2(0xb8, mColRot);
      c.put({0x2d});
      c.op2(0x13, sA);
      c.op2(0xb8, mColFreq);  // 2
      c.put({0x2d});
      c.op2(0x13, sC);
      c.op2(0xb8, mColSing);
      c.op2(0xb8, mColDisj);  // 1
      c.put({0x60, 0x05});
      c.op2(0x13, sC);
      c.op2(0xb8, mColNCop);
      c.op2(0xb9, mListSize);
      c.put({1, 0, 0x60});  // 2 + 1 + 2 = 5
      c.op2(0xbb, cHm);
      c.put({0x59});
      c.op2(0xb7, mHmInit);
      c.op2(0xb8, mColSyncM);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0x13, sB);
      c.op2(0xb9, mMapPut);
      c.put({3, 0, 0x57});
      c.op2(0xb9, mMapSize);
      c.put({1, 0, 0x60});  // 5 + 1 = 6
      c.put({0x2d, 0x05});
      c.op2(0xb9, mListGet);  // index 2 is "B" after rotate!
      c.put({2, 0});
      c.op2(0x13, sB);
      c.op2(0xb6, mStrEq);
      c.put({0x60, 0x10, 7, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 6, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL MiscStdlibTest load\n"), 1;
    rt.loadTransitive();
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("MiscStdlibTest"), "run", "()I", 100))
      return 1;
    unlink(svcJar.c_str());
    gHeap.freeAll();
  }

  return 0;
}

__attribute__((noinline, cold)) static int runCore3Tests(bool verifyIr, bool dumpIr) {
  auto runInterpAndJit = [&](JvmRuntime& rt, JClass* cls, const char* mn, const char* md, int32_t expected) -> bool {
    JMethod* m = rt.findMethod(cls, mn, md);
    if (!m || !m->jitFn)
      return fprintf(stderr, "FAIL %s.%s not JIT-compiled\n", cls->name.c_str(), mn), false;
    bool saved = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *cls, *m, {}).i();
    rt.jitEnabled = saved;
    int32_t jv = (int32_t)((intptr_t (*)())m->jitFn)();
    if (iv != expected || jv != expected)
      return fprintf(stderr, "FAIL %s.%s: interp=%d jit=%d expected=%d\n", cls->name.c_str(), mn, iv, jv, expected), false;
    return true;
  };
  auto writeFileBytes = [](const std::string& p, const std::vector<uint8_t>& data) -> bool {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f)
      return false;
    bool ok = data.empty() || fwrite(data.data(), 1, data.size(), f) == data.size();
    fclose(f);
    return ok;
  };

  // C1. Dynamic Class.forName JIT compile + Object.clone()/Cloneable + Runtime Checks & Exception Hierarchy
  {
    std::string dynDir = "tmp/jvm_c3_dyn";
    mkdir("tmp", 0755);
    mkdir(dynDir.c_str(), 0755);
    std::string plugPath = dynDir + "/DynPlug.class";
    {
      ClassWriter pw("DynPlug");
      {
        ByteBuf c;
        c.put({0x1a, 0x1a, 0x68, 0xac});  // x * x
        pw.addMethod(0x0009, "square", "(I)I", 2, 1, std::move(c.b));
      }
      if (!writeFileBytes(plugPath, pw.finish()))
        return fprintf(stderr, "FAIL write DynPlug.class\n"), 1;
    }

    JvmRuntime rt;
    initRuntimeStreams(rt);
    rt.addClassPath(dynDir);

    // CloneItem implements Cloneable (gap-packed int a, long b, String s)
    {
      ClassWriter cw("CloneItem");
      cw.ifaces.push_back(cw.addClass("java/lang/Cloneable"));
      uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t mObjClone = cw.addMember(CP_Methodref, "java/lang/Object", "clone", "()Ljava/lang/Object;");
      cw.addField(0x0001, "a", "I");
      cw.addField(0x0001, "b", "J");
      cw.addField(0x0001, "s", "Ljava/lang/String;");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mObjInit);
        c.put({0xb1});
        cw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mObjClone);
        c.put({0xb0});
        cw.addMethod(0x0001, "clone", "()Ljava/lang/Object;", 2, 1, std::move(c.b));
      }
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL CloneItem load\n"), 1;
    }
    // NoClone (does NOT implement Cloneable)
    {
      ClassWriter cw("NoClone");
      uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t mObjClone = cw.addMember(CP_Methodref, "java/lang/Object", "clone", "()Ljava/lang/Object;");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mObjInit);
        c.put({0xb1});
        cw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mObjClone);
        c.put({0xb0});
        cw.addMethod(0x0001, "clone", "()Ljava/lang/Object;", 2, 1, std::move(c.b));
      }
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL NoClone load\n"), 1;
    }
    // BadInit (<clinit> throws RuntimeException -> ExceptionInInitializerError)
    {
      ClassWriter cw("BadInit");
      uint16_t cRe = cw.addClass("java/lang/RuntimeException");
      uint16_t mReInit = cw.addMember(CP_Methodref, "java/lang/RuntimeException", "<init>", "(Ljava/lang/String;)V");
      uint16_t sBoom = cw.addString("boom");
      cw.addField(0x0009, "val", "I");
      {
        ByteBuf c;
        c.op2(0xbb, cRe);
        c.put({0x59});
        c.op2(0x13, sBoom);
        c.op2(0xb7, mReInit);
        c.put({0xbf});
        cw.addMethod(0x0008, "<clinit>", "()V", 4, 0, std::move(c.b));
      }
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL BadInit load\n"), 1;
    }
    // AbstractBase + BrokenSub (inherits abstract method without implementing -> AbstractMethodError)
    {
      ClassWriter cw("AbsBase");
      cw.accessFlags = 0x0421;
      uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mObjInit);
        c.put({0xb1});
        cw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      cw.addMethod(0x0401, "ping", "()I", 0, 1, {});
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL AbsBase load\n"), 1;
    }
    {
      ClassWriter cw("BrokenSub", "AbsBase");
      uint16_t mSupInit = cw.addMember(CP_Methodref, "AbsBase", "<init>", "()V");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mSupInit);
        c.put({0xb1});
        cw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL BrokenSub load\n"), 1;
    }

    // Driver class Core1Test
    ClassWriter cw("Core1Test");
    uint16_t cCloneItem = cw.addClass("CloneItem"), cNoClone = cw.addClass("NoClone");
    uint16_t cBroken = cw.addClass("BrokenSub"), cStr = cw.addClass("java/lang/String");
    uint16_t cCls = cw.addClass("java/lang/Class"), cObj = cw.addClass("java/lang/Object");
    uint16_t cInt2D = cw.addClass("[[I");
    uint16_t cCnse = cw.addClass("java/lang/CloneNotSupportedException");
    uint16_t cNpe = cw.addClass("java/lang/NullPointerException");
    uint16_t cNase = cw.addClass("java/lang/NegativeArraySizeException");
    uint16_t cAse = cw.addClass("java/lang/ArrayStoreException");
    uint16_t cCce = cw.addClass("java/lang/ClassCastException");
    uint16_t cAme = cw.addClass("java/lang/AbstractMethodError");
    uint16_t cEiie = cw.addClass("java/lang/ExceptionInInitializerError");
    uint16_t cNcdf = cw.addClass("java/lang/NoClassDefFoundError");
    uint16_t fIntType = cw.addMember(CP_Fieldref, "java/lang/Integer", "TYPE", "Ljava/lang/Class;");
    uint16_t fCiA = cw.addMember(CP_Fieldref, "CloneItem", "a", "I");
    uint16_t fCiB = cw.addMember(CP_Fieldref, "CloneItem", "b", "J");
    uint16_t fCiS = cw.addMember(CP_Fieldref, "CloneItem", "s", "Ljava/lang/String;");
    uint16_t fBadVal = cw.addMember(CP_Fieldref, "BadInit", "val", "I");
    uint16_t mCiInit = cw.addMember(CP_Methodref, "CloneItem", "<init>", "()V");
    uint16_t mCiClone = cw.addMember(CP_Methodref, "CloneItem", "clone", "()Ljava/lang/Object;");
    uint16_t mNcInit = cw.addMember(CP_Methodref, "NoClone", "<init>", "()V");
    uint16_t mNcClone = cw.addMember(CP_Methodref, "NoClone", "clone", "()Ljava/lang/Object;");
    uint16_t mBrInit = cw.addMember(CP_Methodref, "BrokenSub", "<init>", "()V");
    uint16_t mAbsPing = cw.addMember(CP_Methodref, "AbsBase", "ping", "()I");
    uint16_t mForName = cw.addMember(CP_Methodref, "java/lang/Class", "forName", "(Ljava/lang/String;)Ljava/lang/Class;");
    uint16_t mGetMeth = cw.addMember(CP_Methodref, "java/lang/Class", "getMethod", "(Ljava/lang/String;[Ljava/lang/Class;)Ljava/lang/reflect/Method;");
    uint16_t mMInvoke = cw.addMember(CP_Methodref, "java/lang/reflect/Method", "invoke", "(Ljava/lang/Object;[Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mArrClone = cw.addMember(CP_Methodref, "[I", "clone", "()Ljava/lang/Object;");
    uint16_t sPlug = cw.addString("DynPlug"), sSq = cw.addString("square"), sHi = cw.addString("hi");
    {
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x03, 0x3b});  // acc = 0

      // 1) Dynamic Class.forName("DynPlug").getMethod("square", int.class).invoke(null, 7) == 49 -> +10
      c.op2(0x13, sPlug);
      c.op2(0xb8, mForName);
      c.op2(0x13, sSq);
      c.put({0x04});
      c.op2(0xbd, cCls);
      c.put({0x59, 0x03});
      c.op2(0xb2, fIntType);
      c.put({0x53});
      c.op2(0xb6, mGetMeth);
      c.put({0x01, 0x04});
      c.op2(0xbd, cObj);
      c.put({0x59, 0x03, 0x10, 7});
      c.op2(0xb8, mBoxI);
      c.put({0x53});
      c.op2(0xb6, mMInvoke);
      c.op2(0xb6, mUnboxI);
      c.put({0x10, 49, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // 2) CloneItem.clone() shallow copy preserves gap-packed int a, long b, String s + independent mutation -> +15
      c.op2(0xbb, cCloneItem);
      c.put({0x59});
      c.op2(0xb7, mCiInit);
      c.put({0x4c, 0x2b, 0x10, 42});
      c.op2(0xb5, fCiA);
      c.put({0x2b, 0x10, 99, 0x85});
      c.op2(0xb5, fCiB);
      c.put({0x2b});
      c.op2(0x13, sHi);
      c.op2(0xb5, fCiS);
      c.put({0x2b});
      c.op2(0xb6, mCiClone);
      c.op2(0xc0, cCloneItem);
      c.put({0x4d, 0x2c, 0x10, 77});
      c.op2(0xb5, fCiA);  // mutate clone.a = 77; orig.a stays 42!
      c.put({0x2b});
      c.op2(0xb4, fCiA);
      c.put({0x10, 42, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x2c});
      c.op2(0xb4, fCiB);
      c.put({0x10, 99, 0x85, 0x94, 0x9a, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x2c});
      c.op2(0xb4, fCiS);
      c.op2(0x13, sHi);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5

      // 3) NoClone.clone() throws CloneNotSupportedException -> +10
      uint16_t t0 = (uint16_t)c.b.size();
      c.op2(0xbb, cNoClone);
      c.put({0x59});
      c.op2(0xb7, mNcInit);
      c.op2(0xb6, mNcClone);
      c.put({0x57});
      uint16_t e0 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x09});  // goto skip
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});
      ex.push_back({t0, e0, h0, cCnse});

      // 4) int[].clone() -> +5
      c.put({0x05, 0xbc, 10, 0x59, 0x03, 0x10, 11, 0x4f, 0x59, 0x04, 0x10, 22, 0x4f});
      c.op2(0xb6, mArrClone);
      c.put({0x04, 0x2e, 0x10, 22, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});

      // 5) athrow null -> NullPointerException -> +10
      uint16_t t1 = (uint16_t)c.b.size();
      c.put({0x01, 0xbf});
      uint16_t e1 = (uint16_t)c.b.size();
      uint16_t h1 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});
      ex.push_back({t1, e1, h1, cNpe});

      // 6) negative newarray, anewarray, multianewarray -> NegativeArraySizeException (+15)
      uint16_t t2 = (uint16_t)c.b.size();
      c.put({0x02, 0xbc, 10, 0x57});
      uint16_t e2 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x08});
      uint16_t h2 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x08, 0x60, 0x3b});
      ex.push_back({t2, e2, h2, cNase});

      uint16_t t3 = (uint16_t)c.b.size();
      c.put({0x02});
      c.op2(0xbd, cStr);
      c.put({0x57});
      uint16_t e3 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x08});
      uint16_t h3 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x08, 0x60, 0x3b});
      ex.push_back({t3, e3, h3, cNase});

      uint16_t t4 = (uint16_t)c.b.size();
      c.put({0x05, 0x02, 0xc5});
      c.u2(cInt2D);
      c.u1(2);
      c.put({0x57});
      uint16_t e4 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x08});
      uint16_t h4 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x08, 0x60, 0x3b});
      ex.push_back({t4, e4, h4, cNase});

      // 7) aastore type mismatch -> ArrayStoreException -> +10
      uint16_t t5 = (uint16_t)c.b.size();
      c.put({0x05});
      c.op2(0xbd, cStr);
      c.put({0x03, 0x10, 7});
      c.op2(0xb8, mBoxI);
      c.put({0x53});
      uint16_t e5 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x09});
      uint16_t h5 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});
      ex.push_back({t5, e5, h5, cAse});

      // 8) checkcast failure -> ClassCastException -> +5
      uint16_t t6 = (uint16_t)c.b.size();
      c.put({0x10, 5});
      c.op2(0xb8, mBoxI);
      c.op2(0xc0, cStr);
      c.put({0x57});
      uint16_t e6 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x08});
      uint16_t h6 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x08, 0x60, 0x3b});
      ex.push_back({t6, e6, h6, cCce});

      // 9) AbstractMethodError on unimplemented abstract method -> +10
      uint16_t t7 = (uint16_t)c.b.size();
      c.op2(0xbb, cBroken);
      c.put({0x59});
      c.op2(0xb7, mBrInit);
      c.op2(0xb6, mAbsPing);
      c.put({0x57});
      uint16_t e7 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x09});
      uint16_t h7 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});
      ex.push_back({t7, e7, h7, cAme});

      // 10) BadInit.<clinit> throws ExceptionInInitializerError (first run) or NoClassDefFoundError (second run) -> +10
      uint16_t t8 = (uint16_t)c.b.size();
      c.op2(0xb2, fBadVal);
      c.put({0x57});
      uint16_t e8 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x09});
      uint16_t h8 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});
      ex.push_back({t8, e8, h8, cEiie});
      ex.push_back({t8, e8, h8, cNcdf});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL Core1Test load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    // Run interpreter first (with DynPlug NOT loaded yet? No, test dynamic JIT specifically on JIT run!)
    // Reset rt for clean dynamic-JIT check on JIT execution!
    if (!runInterpAndJit(rt, rt.findClass("Core1Test"), "run", "()I", 100))
      return 1;
    // Verify dynamic JIT compilation of DynPlug when loaded under jitEnabled=true
    {
      JvmRuntime rt2;
      initRuntimeStreams(rt2);
      rt2.addClassPath(dynDir);
      auto b1 = cw.finish();
      // Re-use minimal loader class to load DynPlug AFTER jit.compile!
      ClassWriter dw("DynOnly");
      uint16_t cCls2 = dw.addClass("java/lang/Class"), cObj2 = dw.addClass("java/lang/Object");
      uint16_t fIt = dw.addMember(CP_Fieldref, "java/lang/Integer", "TYPE", "Ljava/lang/Class;");
      uint16_t mFn = dw.addMember(CP_Methodref, "java/lang/Class", "forName", "(Ljava/lang/String;)Ljava/lang/Class;");
      uint16_t mGm = dw.addMember(CP_Methodref, "java/lang/Class", "getMethod", "(Ljava/lang/String;[Ljava/lang/Class;)Ljava/lang/reflect/Method;");
      uint16_t mIv = dw.addMember(CP_Methodref, "java/lang/reflect/Method", "invoke", "(Ljava/lang/Object;[Ljava/lang/Object;)Ljava/lang/Object;");
      uint16_t mBi = dw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
      uint16_t mUi = dw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
      uint16_t sP = dw.addString("DynPlug"), sS = dw.addString("square");
      ByteBuf c;
      c.op2(0x13, sP);
      c.op2(0xb8, mFn);
      c.op2(0x13, sS);
      c.put({0x04});
      c.op2(0xbd, cCls2);
      c.put({0x59, 0x03});
      c.op2(0xb2, fIt);
      c.put({0x53});
      c.op2(0xb6, mGm);
      c.put({0x01, 0x04});
      c.op2(0xbd, cObj2);
      c.put({0x59, 0x03, 0x10, 9});
      c.op2(0xb8, mBi);
      c.put({0x53});
      c.op2(0xb6, mIv);
      c.op2(0xb6, mUi);
      c.put({0xac});
      dw.addMethod(0x0009, "run", "()I", 8, 2, std::move(c.b));
      auto db = dw.finish();
      if (!rt2.loadBytes(db.data(), db.size()))
        return fprintf(stderr, "FAIL DynOnly load\n"), 1;
      JvmJit jit2;
      if (!jit2.compile(rt2, verifyIr, dumpIr))
        return 1;
      if (rt2.classMap.count("DynPlug"))
        return fprintf(stderr, "FAIL DynPlug should not be preloaded\n"), 1;
      JMethod* rm = rt2.findMethod(rt2.findClass("DynOnly"), "run", "()I");
      int32_t res = (int32_t)((intptr_t (*)())rm->jitFn)();
      JClass* dynCls = rt2.findClass("DynPlug");
      JMethod* sqM = dynCls ? rt2.findOwnMethod(dynCls, "square", "(I)I") : nullptr;
      if (res != 81 || !sqM || !sqM->jitFn || rt2.extraJits.empty())
        return fprintf(stderr, "FAIL dynamic lazy JIT: res=%d jitFn=%p extraJits=%zu\n", res, sqM ? sqM->jitFn : nullptr, rt2.extraJits.size()), 1;
    }
    unlink(plugPath.c_str());
    gHeap.freeAll();
  }

  // C2. MethodType, MethodHandles, MethodHandle (virtual/static/ctor/getter/setter/bindTo/invokeExact/invokeWithArguments), VarHandle (atomic CAS/getAndAdd/bitwise)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    {
      ClassWriter tw("MhTarget");
      uint16_t mObjInit = tw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t fX = tw.addMember(CP_Fieldref, "MhTarget", "x", "I");
      uint16_t fFlags = tw.addMember(CP_Fieldref, "MhTarget", "flags", "I");
      tw.addField(0x0001, "x", "I");
      tw.addField(0x0001, "flags", "I");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mObjInit);
        c.put({0x2a, 0x1b});
        c.op2(0xb5, fX);
        c.put({0x2a, 0x03});
        c.op2(0xb5, fFlags);
        c.put({0xb1});
        tw.addMethod(0x0001, "<init>", "(I)V", 3, 2, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x1a, 0x1b, 0x60, 0xac});
        tw.addMethod(0x0009, "addStatic", "(II)I", 2, 2, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb4, fX);
        c.put({0x1b, 0x60, 0xac});
        tw.addMethod(0x0001, "addX", "(I)I", 2, 2, std::move(c.b));
      }
      auto b = tw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL MhTarget load\n"), 1;
    }

    ClassWriter cw("InvokeTest");
    uint16_t cTgt = cw.addClass("MhTarget"), cObj = cw.addClass("java/lang/Object");
    uint16_t cCls = cw.addClass("java/lang/Class");
    uint16_t fIntT = cw.addMember(CP_Fieldref, "java/lang/Integer", "TYPE", "Ljava/lang/Class;");
    uint16_t fVoidT = cw.addMember(CP_Fieldref, "java/lang/Void", "TYPE", "Ljava/lang/Class;");
    uint16_t mMt1 = cw.addMember(CP_Methodref, "java/lang/invoke/MethodType", "methodType", "(Ljava/lang/Class;Ljava/lang/Class;)Ljava/lang/invoke/MethodType;");
    uint16_t mMt2 = cw.addMember(CP_Methodref, "java/lang/invoke/MethodType", "methodType", "(Ljava/lang/Class;Ljava/lang/Class;[Ljava/lang/Class;)Ljava/lang/invoke/MethodType;");
    uint16_t mMtDesc = cw.addMember(CP_Methodref, "java/lang/invoke/MethodType", "toMethodDescriptorString", "()Ljava/lang/String;");
    uint16_t mLookup = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles", "lookup", "()Ljava/lang/invoke/MethodHandles$Lookup;");
    uint16_t mFindStat = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles$Lookup", "findStatic", "(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/MethodHandle;");
    uint16_t mFindVirt = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles$Lookup", "findVirtual", "(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/MethodHandle;");
    uint16_t mFindCtor = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles$Lookup", "findConstructor", "(Ljava/lang/Class;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/MethodHandle;");
    uint16_t mFindGet = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles$Lookup", "findGetter", "(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/Class;)Ljava/lang/invoke/MethodHandle;");
    uint16_t mFindSet = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles$Lookup", "findSetter", "(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/Class;)Ljava/lang/invoke/MethodHandle;");
    uint16_t mFindVh = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandles$Lookup", "findVarHandle", "(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/Class;)Ljava/lang/invoke/VarHandle;");
    uint16_t mBindTo = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "bindTo", "(Ljava/lang/Object;)Ljava/lang/invoke/MethodHandle;");
    uint16_t mInvExactII = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "invokeExact", "(II)I");
    uint16_t mInvCtor = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "invoke", "(I)LMhTarget;");
    uint16_t mInvI = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "invoke", "(I)I");
    uint16_t mInvWithArgs = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "invokeWithArguments", "([Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mInvGet = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "invoke", "(LMhTarget;)I");
    uint16_t mInvSet = cw.addMember(CP_Methodref, "java/lang/invoke/MethodHandle", "invoke", "(LMhTarget;I)V");
    uint16_t mVhGetV = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "getVolatile", "(LMhTarget;)I");
    uint16_t mVhSetR = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "setRelease", "(LMhTarget;I)V");
    uint16_t mVhCas = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "compareAndSet", "(LMhTarget;II)Z");
    uint16_t mVhAdd = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "getAndAdd", "(LMhTarget;I)I");
    uint16_t mVhOr = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "getAndBitwiseOr", "(LMhTarget;I)I");
    uint16_t mVhAnd = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "getAndBitwiseAnd", "(LMhTarget;I)I");
    uint16_t mVhXor = cw.addMember(CP_Methodref, "java/lang/invoke/VarHandle", "getAndBitwiseXor", "(LMhTarget;I)I");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mBoxI = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mUnboxI = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t sDesc = cw.addString("(II)I"), sAddS = cw.addString("addStatic"), sAddX = cw.addString("addX");
    uint16_t sX = cw.addString("x"), sFl = cw.addString("flags");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      c.op2(0xb8, mLookup);
      c.put({0x4c});  // loc 1 = lookup

      // 1) MethodType(int, int, int).toMethodDescriptorString() == "(II)I" -> +10
      c.op2(0xb2, fIntT);
      c.op2(0xb2, fIntT);
      c.put({0x04});
      c.op2(0xbd, cCls);
      c.put({0x59, 0x03});
      c.op2(0xb2, fIntT);
      c.put({0x53});
      c.op2(0xb8, mMt2);
      c.put({0x4d, 0x2c});  // loc 2 = mt(II)I
      c.op2(0xb6, mMtDesc);
      c.op2(0x13, sDesc);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // 2) findStatic + invokeExact(13, 29) == 42 -> +15 (25)
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0x13, sAddS);
      c.put({0x2c});
      c.op2(0xb6, mFindStat);
      c.put({0x10, 13, 0x10, 29});
      c.op2(0xb6, mInvExactII);
      c.put({0x10, 42, 0xa0, 0x00, 0x08, 0x1a, 0x10, 15, 0x60, 0x3b});

      // 3) findConstructor(MhTarget, (I)V) -> new MhTarget(10) -> loc 3
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0xb2, fVoidT);
      c.op2(0xb2, fIntT);
      c.op2(0xb8, mMt1);
      c.op2(0xb6, mFindCtor);
      c.put({0x10, 10});
      c.op2(0xb6, mInvCtor);
      c.put({0x4e});  // loc 3 = tgt

      // 4) findVirtual + bindTo(tgt) + invoke(5) == 15 & invokeWithArguments([7]) == 17 -> +20 (45)
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0x13, sAddX);
      c.op2(0xb2, fIntT);
      c.op2(0xb2, fIntT);
      c.op2(0xb8, mMt1);
      c.op2(0xb6, mFindVirt);
      c.put({0x2d});
      c.op2(0xb6, mBindTo);
      c.put({0x59, 0x08});
      c.op2(0xb6, mInvI);
      c.put({0x10, 15, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x04});
      c.op2(0xbd, cObj);
      c.put({0x59, 0x03, 0x10, 7});
      c.op2(0xb8, mBoxI);
      c.put({0x53});
      c.op2(0xb6, mInvWithArgs);
      c.op2(0xb6, mUnboxI);
      c.put({0x10, 17, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // 5) findSetter/findGetter: set x = 20, get x == 20 -> +15 (60)
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0x13, sX);
      c.op2(0xb2, fIntT);
      c.op2(0xb6, mFindSet);
      c.put({0x2d, 0x10, 20});
      c.op2(0xb6, mInvSet);
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0x13, sX);
      c.op2(0xb2, fIntT);
      c.op2(0xb6, mFindGet);
      c.put({0x2d});
      c.op2(0xb6, mInvGet);
      c.put({0x10, 20, 0xa0, 0x00, 0x08, 0x1a, 0x10, 15, 0x60, 0x3b});

      // 6) VarHandle atomic ops on tgt.x & tgt.flags -> +40 (100)
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0x13, sX);
      c.op2(0xb2, fIntT);
      c.op2(0xb6, mFindVh);
      c.put({0x3a, 4});  // loc 4 = vhX
      c.put({0x19, 4, 0x2d, 0x10, 20, 0x10, 30});
      c.op2(0xb6, mVhCas);  // true (20->30)
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 4, 0x2d, 0x10, 20, 0x10, 99});
      c.op2(0xb6, mVhCas);  // false (already 30)
      c.put({0x9a, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 4, 0x2d, 0x10, 12});
      c.op2(0xb6, mVhAdd);  // prev=30, now 42
      c.put({0x10, 30, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // Bitwise on flags: setRelease(0x03), or(0x0C)->0x0F, xor(0x05)->0x0A, and(0x0E)->0x0A, getVolatile==0x0A -> +10
      c.put({0x2b});
      c.op2(0x13, cTgt);
      c.op2(0x13, sFl);
      c.op2(0xb2, fIntT);
      c.op2(0xb6, mFindVh);
      c.put({0x3a, 5, 0x19, 5, 0x2d, 0x06});
      c.op2(0xb6, mVhSetR);
      c.put({0x19, 5, 0x2d, 0x10, 0x0c});
      c.op2(0xb6, mVhOr);
      c.put({0x57, 0x19, 5, 0x2d, 0x08});
      c.op2(0xb6, mVhXor);
      c.put({0x57, 0x19, 5, 0x2d, 0x10, 0x0e});
      c.op2(0xb6, mVhAnd);
      c.put({0x57, 0x19, 5, 0x2d});
      c.op2(0xb6, mVhGetV);
      c.put({0x10, 0x0a, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 6, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL InvokeTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("InvokeTest"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // C3. ClassLoader (getResourceAsStream from JAR & dir) + Class Reflection Completeness + reflect.Array & Modifier
  {
    std::string resDir = "tmp/jvm_c3_res";
    std::string resJar = "tmp/jvm_c3_res.jar";
    mkdir("tmp", 0755);
    mkdir(resDir.c_str(), 0755);
    std::string dirTxt = resDir + "/hello.txt";
    std::string dirContent = "from-dir";
    std::string jarContent = "from-jar";
    if (!writeFileBytes(dirTxt, std::vector<uint8_t>(dirContent.begin(), dirContent.end())))
      return fprintf(stderr, "FAIL write hello.txt\n"), 1;
    if (!writeZipFile(resJar, {{"pkg/data.txt", std::vector<uint8_t>(jarContent.begin(), jarContent.end()), true}}))
      return fprintf(stderr, "FAIL write resJar\n"), 1;

    JvmRuntime rt;
    initRuntimeStreams(rt);
    rt.addClassPath(resDir);
    rt.addClassPath(resJar);
    auto colB = buildColorEnumClass();
    if (!rt.loadBytes(colB.data(), colB.size()))
      return fprintf(stderr, "FAIL Color load\n"), 1;
    // Sample record class
    {
      ClassWriter rw("PtRec", "java/lang/Record");
      rw.accessFlags = 0x0031;  // PUBLIC | FINAL | SUPER
      uint16_t mRecInit = rw.addMember(CP_Methodref, "java/lang/Record", "<init>", "()V");
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mRecInit);
      c.put({0xb1});
      rw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      auto b = rw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL PtRec load\n"), 1;
    }

    ClassWriter cw("ReflFullTest");
    uint16_t cColor = cw.addClass("Color"), cRec = cw.addClass("PtRec");
    uint16_t cIntArr = cw.addClass("[I"), cStr = cw.addClass("java/lang/String");
    uint16_t cObj = cw.addClass("java/lang/Object");
    uint16_t fIntT = cw.addMember(CP_Fieldref, "java/lang/Integer", "TYPE", "Ljava/lang/Class;");
    uint16_t mSysCl = cw.addMember(CP_Methodref, "java/lang/ClassLoader", "getSystemClassLoader", "()Ljava/lang/ClassLoader;");
    uint16_t mClRes = cw.addMember(CP_Methodref, "java/lang/ClassLoader", "getResourceAsStream", "(Ljava/lang/String;)Ljava/io/InputStream;");
    uint16_t mClsRes = cw.addMember(CP_Methodref, "java/lang/Class", "getResourceAsStream", "(Ljava/lang/String;)Ljava/io/InputStream;");
    uint16_t mIsReadAll = cw.addMember(CP_Methodref, "java/io/InputStream", "readAllBytes", "()[B");
    uint16_t mStrNew = cw.addMember(CP_Methodref, "java/lang/String", "<init>", "([B)V");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mGetCtors = cw.addMember(CP_Methodref, "java/lang/Class", "getDeclaredConstructors", "()[Ljava/lang/reflect/Constructor;");
    uint16_t mGetComp = cw.addMember(CP_Methodref, "java/lang/Class", "getComponentType", "()Ljava/lang/Class;");
    uint16_t mGetMod = cw.addMember(CP_Methodref, "java/lang/Class", "getModifiers", "()I");
    uint16_t mIsEnum = cw.addMember(CP_Methodref, "java/lang/Class", "isEnum", "()Z");
    uint16_t mEnumConsts = cw.addMember(CP_Methodref, "java/lang/Class", "getEnumConstants", "()[Ljava/lang/Object;");
    uint16_t mIsRec = cw.addMember(CP_Methodref, "java/lang/Class", "isRecord", "()Z");
    uint16_t mCast = cw.addMember(CP_Methodref, "java/lang/Class", "cast", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mAsSub = cw.addMember(CP_Methodref, "java/lang/Class", "asSubclass", "(Ljava/lang/Class;)Ljava/lang/Class;");
    uint16_t mArrNew = cw.addMember(CP_Methodref, "java/lang/reflect/Array", "newInstance", "(Ljava/lang/Class;I)Ljava/lang/Object;");
    uint16_t mArrLen = cw.addMember(CP_Methodref, "java/lang/reflect/Array", "getLength", "(Ljava/lang/Object;)I");
    uint16_t mArrSetI = cw.addMember(CP_Methodref, "java/lang/reflect/Array", "setInt", "(Ljava/lang/Object;II)V");
    uint16_t mArrGetI = cw.addMember(CP_Methodref, "java/lang/reflect/Array", "getInt", "(Ljava/lang/Object;I)I");
    uint16_t mModPub = cw.addMember(CP_Methodref, "java/lang/reflect/Modifier", "isPublic", "(I)Z");
    uint16_t mModFin = cw.addMember(CP_Methodref, "java/lang/reflect/Modifier", "isFinal", "(I)Z");
    uint16_t mModStr = cw.addMember(CP_Methodref, "java/lang/reflect/Modifier", "toString", "(I)Ljava/lang/String;");
    uint16_t sDirRes = cw.addString("hello.txt"), sJarRes = cw.addString("/pkg/data.txt");
    uint16_t sDirExp = cw.addString("from-dir"), sJarExp = cw.addString("from-jar");
    uint16_t sPubFin = cw.addString("public final");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0

      // 1) ClassLoader.getSystemClassLoader().getResourceAsStream("hello.txt") -> "from-dir" (+15)
      c.op2(0xb8, mSysCl);
      c.op2(0x13, sDirRes);
      c.op2(0xb6, mClRes);
      c.op2(0xb6, mIsReadAll);
      c.op2(0xbb, cStr);
      c.put({0x5a, 0x5f});
      c.op2(0xb7, mStrNew);
      c.op2(0x13, sDirExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 15, 0x68, 0x1a, 0x60, 0x3b});

      // 2) PtRec.class.getResourceAsStream("/pkg/data.txt") -> "from-jar" (+15 -> 30)
      c.op2(0x13, cRec);
      c.op2(0x13, sJarRes);
      c.op2(0xb6, mClsRes);
      c.op2(0xb6, mIsReadAll);
      c.op2(0xbb, cStr);
      c.put({0x5a, 0x5f});
      c.op2(0xb7, mStrNew);
      c.op2(0x13, sJarExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 15, 0x68, 0x1a, 0x60, 0x3b});

      // 3) Class reflection: getComponentType([I)==int.class, isEnum/getEnumConstants(Color)==3, isRecord(PtRec), getDeclaredConstructors==1, cast & asSubclass -> +35 (65)
      c.op2(0x13, cIntArr);
      c.op2(0xb6, mGetComp);
      c.op2(0xb2, fIntT);
      c.put({0xa6, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.op2(0x13, cColor);
      c.op2(0xb6, mIsEnum);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x13, cColor);
      c.op2(0xb6, mEnumConsts);
      c.put({0xbe, 0x06, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x13, cRec);
      c.op2(0xb6, mIsRec);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x13, cRec);
      c.op2(0xb6, mGetCtors);
      c.put({0xbe, 0x04, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x13, cStr);
      c.op2(0x13, sDirExp);
      c.op2(0xb6, mCast);
      c.op2(0x13, sDirExp);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x13, cStr);
      c.op2(0x13, cObj);
      c.op2(0xb6, mAsSub);
      c.op2(0x13, cStr);
      c.put({0xa6, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});

      // 4) reflect.Array: newInstance(int.class, 4), setInt(2, 55), getInt(2)==55, getLength==4 -> +20 (85)
      c.op2(0xb2, fIntT);
      c.put({0x07});
      c.op2(0xb8, mArrNew);
      c.put({0x4c, 0x2b, 0x05, 0x10, 55});
      c.op2(0xb8, mArrSetI);
      c.put({0x2b, 0x05});
      c.op2(0xb8, mArrGetI);
      c.put({0x10, 55, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb8, mArrLen);
      c.put({0x07, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // 5) reflect.Modifier on PtRec.class.getModifiers() -> isPublic && isFinal && toString=="public final" -> +15 (100)
      c.op2(0x13, cRec);
      c.op2(0xb6, mGetMod);
      c.put({0x3c, 0x1b});
      c.op2(0xb8, mModPub);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.put({0x1b});
      c.op2(0xb8, mModFin);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.put({0x1b});
      c.op2(0xb8, mModStr);
      c.op2(0x13, sPubFin);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL ReflFullTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("ReflFullTest"), "run", "()I", 105))
      return 1;
    unlink(dirTxt.c_str());
    unlink(resJar.c_str());
    gHeap.freeAll();
  }

  // C4. ObjectOutputStream & ObjectInputStream (cycles, superclass, transient, collections, NotSerializableException)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    {
      ClassWriter bw("SerBase");
      bw.ifaces.push_back(bw.addClass("java/io/Serializable"));
      uint16_t mObjInit = bw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      bw.addField(0x0001, "baseId", "I");
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mObjInit);
      c.put({0xb1});
      bw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      auto b = bw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL SerBase load\n"), 1;
    }
    {
      ClassWriter nw("SerNode", "SerBase");
      uint16_t mSupInit = nw.addMember(CP_Methodref, "SerBase", "<init>", "()V");
      nw.addField(0x0001, "name", "Ljava/lang/String;");
      nw.addField(0x0081, "secret", "I");  // public transient int secret
      nw.addField(0x0001, "next", "LSerNode;");
      nw.addField(0x0001, "tags", "Ljava/util/ArrayList;");
      nw.addField(0x0001, "meta", "Ljava/util/HashMap;");
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mSupInit);
      c.put({0xb1});
      nw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      auto b = nw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL SerNode load\n"), 1;
    }
    {
      ClassWriter pw("NotSer");
      uint16_t mObjInit = pw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, mObjInit);
      c.put({0xb1});
      pw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      auto b = pw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL NotSer load\n"), 1;
    }

    ClassWriter cw("SerTest");
    uint16_t cNode = cw.addClass("SerNode"), cNotSer = cw.addClass("NotSer");
    uint16_t cBaos = cw.addClass("java/io/ByteArrayOutputStream"), cBais = cw.addClass("java/io/ByteArrayInputStream");
    uint16_t cOos = cw.addClass("java/io/ObjectOutputStream"), cOis = cw.addClass("java/io/ObjectInputStream");
    uint16_t cAl = cw.addClass("java/util/ArrayList"), cHm = cw.addClass("java/util/HashMap");
    uint16_t cNse = cw.addClass("java/io/NotSerializableException");
    uint16_t fBase = cw.addMember(CP_Fieldref, "SerNode", "baseId", "I");
    uint16_t fName = cw.addMember(CP_Fieldref, "SerNode", "name", "Ljava/lang/String;");
    uint16_t fSec = cw.addMember(CP_Fieldref, "SerNode", "secret", "I");
    uint16_t fNext = cw.addMember(CP_Fieldref, "SerNode", "next", "LSerNode;");
    uint16_t fTags = cw.addMember(CP_Fieldref, "SerNode", "tags", "Ljava/util/ArrayList;");
    uint16_t fMeta = cw.addMember(CP_Fieldref, "SerNode", "meta", "Ljava/util/HashMap;");
    uint16_t mNodeInit = cw.addMember(CP_Methodref, "SerNode", "<init>", "()V");
    uint16_t mNsInit = cw.addMember(CP_Methodref, "NotSer", "<init>", "()V");
    uint16_t mBaosInit = cw.addMember(CP_Methodref, "java/io/ByteArrayOutputStream", "<init>", "()V");
    uint16_t mBaosArr = cw.addMember(CP_Methodref, "java/io/ByteArrayOutputStream", "toByteArray", "()[B");
    uint16_t mBaisInit = cw.addMember(CP_Methodref, "java/io/ByteArrayInputStream", "<init>", "([B)V");
    uint16_t mOosInit = cw.addMember(CP_Methodref, "java/io/ObjectOutputStream", "<init>", "(Ljava/io/OutputStream;)V");
    uint16_t mOosWr = cw.addMember(CP_Methodref, "java/io/ObjectOutputStream", "writeObject", "(Ljava/lang/Object;)V");
    uint16_t mOisInit = cw.addMember(CP_Methodref, "java/io/ObjectInputStream", "<init>", "(Ljava/io/InputStream;)V");
    uint16_t mOisRd = cw.addMember(CP_Methodref, "java/io/ObjectInputStream", "readObject", "()Ljava/lang/Object;");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mAlGet = cw.addMember(CP_Methodref, "java/util/ArrayList", "get", "(I)Ljava/lang/Object;");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t mHmPut = cw.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmGet = cw.addMember(CP_Methodref, "java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sA = cw.addString("Alpha"), sB = cw.addString("Beta"), sT = cw.addString("tag1"), sK = cw.addString("k"), sV = cw.addString("v");
    {
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x03, 0x3b});  // acc = 0
      // Create cyclic pair a <-> b
      c.op2(0xbb, cNode);
      c.put({0x59});
      c.op2(0xb7, mNodeInit);
      c.put({0x4c});  // loc 1 = a
      c.op2(0xbb, cNode);
      c.put({0x59});
      c.op2(0xb7, mNodeInit);
      c.put({0x4d});  // loc 2 = b
      c.put({0x2b, 0x10, 17});
      c.op2(0xb5, fBase);
      c.put({0x2b});
      c.op2(0x13, sA);
      c.op2(0xb5, fName);
      c.put({0x2b, 0x10, 77});
      c.op2(0xb5, fSec);
      c.put({0x2b, 0x2c});
      c.op2(0xb5, fNext);
      c.put({0x2c});
      c.op2(0x13, sB);
      c.op2(0xb5, fName);
      c.put({0x2c, 0x2b});
      c.op2(0xb5, fNext);
      // tags = ["tag1"], meta = {"k": "v"}
      c.op2(0xbb, cAl);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x59});
      c.op2(0x13, sT);
      c.op2(0xb6, mAlAdd);
      c.put({0x57, 0x2b, 0x5f});
      c.op2(0xb5, fTags);
      c.op2(0xbb, cHm);
      c.put({0x59});
      c.op2(0xb7, mHmInit);
      c.put({0x59});
      c.op2(0x13, sK);
      c.op2(0x13, sV);
      c.op2(0xb6, mHmPut);
      c.put({0x57, 0x2b, 0x5f});
      c.op2(0xb5, fMeta);

      // Serialize a
      c.op2(0xbb, cBaos);
      c.put({0x59});
      c.op2(0xb7, mBaosInit);
      c.put({0x4e});  // loc 3 = baos
      c.op2(0xbb, cOos);
      c.put({0x59, 0x2d});
      c.op2(0xb7, mOosInit);
      c.put({0x3a, 4, 0x19, 4, 0x2b});
      c.op2(0xb6, mOosWr);

      // Deserialize into loc 5 = da
      c.op2(0xbb, cOis);
      c.put({0x59});
      c.op2(0xbb, cBais);
      c.put({0x59, 0x2d});
      c.op2(0xb6, mBaosArr);
      c.op2(0xb7, mBaisInit);
      c.op2(0xb7, mOisInit);
      c.op2(0xb6, mOisRd);
      c.op2(0xc0, cNode);
      c.put({0x3a, 5});

      // Verify: da != a (+10), da.next.next == da (+20), da.baseId == 17 (+10), da.secret == 0 (+15),
      // da.next.name == "Beta" (+15), da.tags.get(0) == "tag1" (+10), da.meta.get("k") == "v" (+10)
      c.put({0x19, 5, 0x2b, 0xa5, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb4, fNext);
      c.op2(0xb4, fNext);
      c.put({0x19, 5, 0xa6, 0x00, 0x08, 0x1a, 0x10, 20, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb4, fBase);
      c.put({0x10, 17, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb4, fSec);
      c.put({0x9a, 0x00, 0x08, 0x1a, 0x10, 15, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb4, fNext);
      c.op2(0xb4, fName);
      c.op2(0x13, sB);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 15, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb4, fTags);
      c.put({0x03});
      c.op2(0xb6, mAlGet);
      c.op2(0x13, sT);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb4, fMeta);
      c.op2(0x13, sK);
      c.op2(0xb6, mHmGet);
      c.op2(0x13, sV);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // NotSerializableException -> +10 (100)
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x19, 4});
      c.op2(0xbb, cNotSer);
      c.put({0x59});
      c.op2(0xb7, mNsInit);
      c.op2(0xb6, mOosWr);
      uint16_t e0 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x09});
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 10, 0x60, 0x3b});
      ex.push_back({t0, e0, h0, cNse});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 7, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL SerTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("SerTest"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // C5. NIO Selector + SelectionKey + Pipe (non-blocking poll() readiness)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("SelectorPipeTest");
    uint16_t cStr = cw.addClass("java/lang/String");
    uint16_t mPipeOpen = cw.addMember(CP_Methodref, "java/nio/channels/Pipe", "open", "()Ljava/nio/channels/Pipe;");
    uint16_t mPipeSrc = cw.addMember(CP_Methodref, "java/nio/channels/Pipe", "source", "()Ljava/nio/channels/Pipe$SourceChannel;");
    uint16_t mPipeSnk = cw.addMember(CP_Methodref, "java/nio/channels/Pipe", "sink", "()Ljava/nio/channels/Pipe$SinkChannel;");
    uint16_t mSelOpen = cw.addMember(CP_Methodref, "java/nio/channels/Selector", "open", "()Ljava/nio/channels/Selector;");
    uint16_t mSelNow = cw.addMember(CP_Methodref, "java/nio/channels/Selector", "selectNow", "()I");
    uint16_t mSelTmo = cw.addMember(CP_Methodref, "java/nio/channels/Selector", "select", "(J)I");
    uint16_t mSelKeys = cw.addMember(CP_Methodref, "java/nio/channels/Selector", "selectedKeys", "()Ljava/util/Set;");
    uint16_t mSelClose = cw.addMember(CP_Methodref, "java/nio/channels/Selector", "close", "()V");
    uint16_t mSetClear = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "clear", "()V");
    uint16_t mSrcBlk = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SourceChannel", "configureBlocking", "(Z)Ljava/nio/channels/SelectableChannel;");
    uint16_t mSnkBlk = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SinkChannel", "configureBlocking", "(Z)Ljava/nio/channels/SelectableChannel;");
    uint16_t mSrcReg = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SourceChannel", "register", "(Ljava/nio/channels/Selector;ILjava/lang/Object;)Ljava/nio/channels/SelectionKey;");
    uint16_t mSnkReg = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SinkChannel", "register", "(Ljava/nio/channels/Selector;I)Ljava/nio/channels/SelectionKey;");
    uint16_t mSrcRead = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SourceChannel", "read", "(Ljava/nio/ByteBuffer;)I");
    uint16_t mSnkWrite = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SinkChannel", "write", "(Ljava/nio/ByteBuffer;)I");
    uint16_t mSrcClose = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SourceChannel", "close", "()V");
    uint16_t mSnkClose = cw.addMember(CP_Methodref, "java/nio/channels/Pipe$SinkChannel", "close", "()V");
    uint16_t mKeyWr = cw.addMember(CP_Methodref, "java/nio/channels/SelectionKey", "isWritable", "()Z");
    uint16_t mKeyRd = cw.addMember(CP_Methodref, "java/nio/channels/SelectionKey", "isReadable", "()Z");
    uint16_t mKeyAtt = cw.addMember(CP_Methodref, "java/nio/channels/SelectionKey", "attachment", "()Ljava/lang/Object;");
    uint16_t fOpRd = cw.addMember(CP_Fieldref, "java/nio/channels/SelectionKey", "OP_READ", "I");
    uint16_t fOpWr = cw.addMember(CP_Fieldref, "java/nio/channels/SelectionKey", "OP_WRITE", "I");
    uint16_t mBbWrap = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "wrap", "([B)Ljava/nio/ByteBuffer;");
    uint16_t mBbAlloc = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "allocate", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbArr = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "array", "()[B");
    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "()[B");
    uint16_t mStrNew = cw.addMember(CP_Methodref, "java/lang/String", "<init>", "([BII)V");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sMsg = cw.addString("hello-pipe"), sAtt = cw.addString("att1");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0
      c.op2(0xb8, mPipeOpen);
      c.put({0x59});
      c.op2(0xb6, mPipeSrc);
      c.put({0x4c});  // loc 1 = src
      c.op2(0xb6, mPipeSnk);
      c.put({0x4d});  // loc 2 = snk
      c.put({0x2b, 0x03});
      c.op2(0xb6, mSrcBlk);
      c.put({0x57, 0x2c, 0x03});
      c.op2(0xb6, mSnkBlk);
      c.put({0x57});
      c.op2(0xb8, mSelOpen);
      c.put({0x4e});  // loc 3 = sel
      c.put({0x2b, 0x2d});
      c.op2(0xb2, fOpRd);
      c.op2(0x13, sAtt);
      c.op2(0xb6, mSrcReg);
      c.put({0x3a, 4});  // loc 4 = rdKey
      c.put({0x2c, 0x2d});
      c.op2(0xb2, fOpWr);
      c.op2(0xb6, mSnkReg);
      c.put({0x3a, 5});  // loc 5 = wrKey

      // selectNow() >= 1, wrKey.isWritable() == true, rdKey.isReadable() == false -> +30
      c.put({0x2d});
      c.op2(0xb6, mSelNow);
      c.put({0x9e, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 5});
      c.op2(0xb6, mKeyWr);
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 4});
      c.op2(0xb6, mKeyRd);
      c.put({0x9a, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // Write "hello-pipe" to sink
      c.put({0x2c});
      c.op2(0x13, sMsg);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb8, mBbWrap);
      c.op2(0xb6, mSnkWrite);
      c.put({0x10, 10, 0xa0, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});  // +10 (40)

      // Clear selectedKeys, select(1000) -> rdKey.isReadable() && attachment=="att1" -> +30 (70)
      c.put({0x2d});
      c.op2(0xb6, mSelKeys);
      c.op2(0xb9, mSetClear);
      c.put({1, 0, 0x2d, 0x11, 0x03, 0xe8, 0x85});  // 1000L
      c.op2(0xb6, mSelTmo);
      c.put({0x9e, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 4});
      c.op2(0xb6, mKeyRd);
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x19, 4});
      c.op2(0xb6, mKeyAtt);
      c.op2(0x13, sAtt);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});

      // Read back from source into ByteBuffer -> "hello-pipe" -> +30 (100)
      c.put({0x10, 32});
      c.op2(0xb8, mBbAlloc);
      c.put({0x3a, 6, 0x2b, 0x19, 6});
      c.op2(0xb6, mSrcRead);
      c.put({0x36, 7});  // loc 7 = nread
      c.op2(0xbb, cStr);
      c.put({0x59, 0x19, 6});
      c.op2(0xb6, mBbArr);
      c.put({0x03, 0x15, 7});
      c.op2(0xb7, mStrNew);
      c.op2(0x13, sMsg);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 30, 0x68, 0x1a, 0x60, 0x3b});

      c.put({0x2b});
      c.op2(0xb6, mSrcClose);
      c.put({0x2c});
      c.op2(0xb6, mSnkClose);
      c.put({0x2d});
      c.op2(0xb6, mSelClose);
      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 8, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL SelectorPipeTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("SelectorPipeTest"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // C6. HttpClient / HttpRequest / HttpResponse / HttpURLConnection + HTTP/1.1 wire builder & chunked parser
  {
    // Verify HTTP/1.1 wire serializer & chunked response parser directly
    ParsedUri pu;
    if (!parseRfc3986("http://example.com:8080/v1/items?a=1", pu))
      return fprintf(stderr, "FAIL HTTP URI parse\n"), 1;
    std::string reqWire = httpBuildWireRequest("POST", pu, {{"Content-Type", "text/plain"}}, (const uint8_t*)"abc", 3);
    if (reqWire.find("POST /v1/items?a=1 HTTP/1.1\r\n") != 0 || reqWire.find("Host: example.com:8080\r\n") == std::string::npos ||
        reqWire.find("Content-Length: 3\r\n") == std::string::npos || reqWire.rfind("\r\n\r\nabc") == std::string::npos)
      return fprintf(stderr, "FAIL httpBuildWireRequest\n"), 1;
    std::string chunkedResp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Custom: ok\r\n\r\n5\r\nHello\r\n7\r\n, Rivr!\r\n0\r\n\r\n";
    int32_t stCode = 0;
    std::string stMsg;
    std::vector<std::pair<std::string, std::string>> rh;
    std::vector<uint8_t> rb;
    if (!httpParseWireResponse((const uint8_t*)chunkedResp.data(), chunkedResp.size(), stCode, stMsg, rh, rb) ||
        stCode != 200 || stMsg != "OK" || std::string(rb.begin(), rb.end()) != "Hello, Rivr!" || rh.size() != 2)
      return fprintf(stderr, "FAIL httpParseWireResponse chunked\n"), 1;

    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("HttpTest");
    uint16_t cUrl = cw.addClass("java/net/URL"), cIoe = cw.addClass("java/io/IOException");
    uint16_t mUriCreate = cw.addMember(CP_Methodref, "java/net/URI", "create", "(Ljava/lang/String;)Ljava/net/URI;");
    uint16_t mReqNewB = cw.addMember(CP_Methodref, "java/net/http/HttpRequest", "newBuilder", "(Ljava/net/URI;)Ljava/net/http/HttpRequest$Builder;");
    uint16_t mReqHdr = cw.addMember(CP_Methodref, "java/net/http/HttpRequest$Builder", "header", "(Ljava/lang/String;Ljava/lang/String;)Ljava/net/http/HttpRequest$Builder;");
    uint16_t mReqPost = cw.addMember(CP_Methodref, "java/net/http/HttpRequest$Builder", "POST", "(Ljava/net/http/HttpRequest$BodyPublisher;)Ljava/net/http/HttpRequest$Builder;");
    uint16_t mReqBuild = cw.addMember(CP_Methodref, "java/net/http/HttpRequest$Builder", "build", "()Ljava/net/http/HttpRequest;");
    uint16_t mBpStr = cw.addMember(CP_Methodref, "java/net/http/HttpRequest$BodyPublishers", "ofString", "(Ljava/lang/String;)Ljava/net/http/HttpRequest$BodyPublisher;");
    uint16_t mReqMeth = cw.addMember(CP_Methodref, "java/net/http/HttpRequest", "method", "()Ljava/lang/String;");
    uint16_t mReqHdrs = cw.addMember(CP_Methodref, "java/net/http/HttpRequest", "headers", "()Ljava/net/http/HttpHeaders;");
    uint16_t mHdrFirst = cw.addMember(CP_Methodref, "java/net/http/HttpHeaders", "firstValue", "(Ljava/lang/String;)Ljava/util/Optional;");
    uint16_t mOptGet = cw.addMember(CP_Methodref, "java/util/Optional", "get", "()Ljava/lang/Object;");
    uint16_t mHcNew = cw.addMember(CP_Methodref, "java/net/http/HttpClient", "newHttpClient", "()Ljava/net/http/HttpClient;");
    uint16_t mHcSend = cw.addMember(CP_Methodref, "java/net/http/HttpClient", "send", "(Ljava/net/http/HttpRequest;Ljava/net/http/HttpResponse$BodyHandler;)Ljava/net/http/HttpResponse;");
    uint16_t mBhStr = cw.addMember(CP_Methodref, "java/net/http/HttpResponse$BodyHandlers", "ofString", "()Ljava/net/http/HttpResponse$BodyHandler;");
    uint16_t mUrlInit = cw.addMember(CP_Methodref, "java/net/URL", "<init>", "(Ljava/lang/String;)V");
    uint16_t mUrlOpen = cw.addMember(CP_Methodref, "java/net/URL", "openConnection", "()Ljava/net/URLConnection;");
    uint16_t mUcSetM = cw.addMember(CP_Methodref, "java/net/HttpURLConnection", "setRequestMethod", "(Ljava/lang/String;)V");
    uint16_t mUcGetM = cw.addMember(CP_Methodref, "java/net/HttpURLConnection", "getRequestMethod", "()Ljava/lang/String;");
    uint16_t mUcSetP = cw.addMember(CP_Methodref, "java/net/HttpURLConnection", "setRequestProperty", "(Ljava/lang/String;Ljava/lang/String;)V");
    uint16_t mUcGetP = cw.addMember(CP_Methodref, "java/net/HttpURLConnection", "getRequestProperty", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sUri = cw.addString("http://127.0.0.1:1/test"), sHk = cw.addString("X-Token"), sHv = cw.addString("abc123");
    uint16_t sBody = cw.addString("hello"), sPost = cw.addString("POST"), sPut = cw.addString("PUT");
    {
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x03, 0x3b});
      // Build HttpRequest -> verify method=="POST" (+20) and header X-Token=="abc123" (+20)
      c.op2(0x13, sUri);
      c.op2(0xb8, mUriCreate);
      c.op2(0xb8, mReqNewB);
      c.op2(0x13, sHk);
      c.op2(0x13, sHv);
      c.op2(0xb6, mReqHdr);
      c.op2(0x13, sBody);
      c.op2(0xb8, mBpStr);
      c.op2(0xb6, mReqPost);
      c.op2(0xb6, mReqBuild);
      c.put({0x4c, 0x2b});
      c.op2(0xb6, mReqMeth);
      c.op2(0x13, sPost);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 20, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2b});
      c.op2(0xb6, mReqHdrs);
      c.op2(0x13, sHk);
      c.op2(0xb6, mHdrFirst);
      c.op2(0xb6, mOptGet);
      c.op2(0x13, sHv);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 20, 0x68, 0x1a, 0x60, 0x3b});

      // HttpClient.send to unreachable 127.0.0.1:1 cleanly throws IOException -> +30 (70)
      uint16_t t0 = (uint16_t)c.b.size();
      c.op2(0xb8, mHcNew);
      c.put({0x2b});
      c.op2(0xb8, mBhStr);
      c.op2(0xb6, mHcSend);
      c.put({0x57});
      uint16_t e0 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x09});
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x10, 30, 0x60, 0x3b});
      ex.push_back({t0, e0, h0, cIoe});

      // URL.openConnection() -> HttpURLConnection method & request property -> +30 (100)
      c.op2(0xbb, cUrl);
      c.put({0x59});
      c.op2(0x13, sUri);
      c.op2(0xb7, mUrlInit);
      c.op2(0xb6, mUrlOpen);
      c.put({0x4d, 0x2c});
      c.op2(0x13, sPut);
      c.op2(0xb6, mUcSetM);
      c.put({0x2c});
      c.op2(0x13, sHk);
      c.op2(0x13, sHv);
      c.op2(0xb6, mUcSetP);
      c.put({0x2c});
      c.op2(0xb6, mUcGetM);
      c.op2(0x13, sPut);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 15, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0x13, sHk);
      c.op2(0xb6, mUcGetP);
      c.op2(0x13, sHv);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 15, 0x68, 0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 4, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL HttpTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("HttpTest"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // C7. Comparator Combinators + Regex Completeness (flags, quote, named groups, appendReplacement/appendTail)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("CmpRegexTest");
    uint16_t cAl = cw.addClass("java/util/ArrayList"), cSb = cw.addClass("java/lang/StringBuilder");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mAlGet = cw.addMember(CP_Methodref, "java/util/ArrayList", "get", "(I)Ljava/lang/Object;");
    uint16_t mAlSort = cw.addMember(CP_Methodref, "java/util/ArrayList", "sort", "(Ljava/util/Comparator;)V");
    uint16_t mCmpNat = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "naturalOrder", "()Ljava/util/Comparator;");
    uint16_t mCmpRev = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "reversed", "()Ljava/util/Comparator;");
    uint16_t mCmpNullF = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "nullsFirst", "(Ljava/util/Comparator;)Ljava/util/Comparator;");
    uint16_t mCmpInt = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "comparingInt", "(Ljava/util/function/ToIntFunction;)Ljava/util/Comparator;");
    uint16_t mCmpThen = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "thenComparing", "(Ljava/util/Comparator;)Ljava/util/Comparator;");
    uint16_t mStrLen = cw.addMember(CP_Methodref, "java/lang/String", "length", "()I");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mPatComp = cw.addMember(CP_Methodref, "java/util/regex/Pattern", "compile", "(Ljava/lang/String;I)Ljava/util/regex/Pattern;");
    uint16_t mPatQuote = cw.addMember(CP_Methodref, "java/util/regex/Pattern", "quote", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mPatMatch = cw.addMember(CP_Methodref, "java/util/regex/Pattern", "matcher", "(Ljava/lang/CharSequence;)Ljava/util/regex/Matcher;");
    uint16_t mMFind = cw.addMember(CP_Methodref, "java/util/regex/Matcher", "find", "()Z");
    uint16_t mMMatches = cw.addMember(CP_Methodref, "java/util/regex/Matcher", "matches", "()Z");
    uint16_t mMGrpS = cw.addMember(CP_Methodref, "java/util/regex/Matcher", "group", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mMAppR = cw.addMember(CP_Methodref, "java/util/regex/Matcher", "appendReplacement", "(Ljava/lang/StringBuilder;Ljava/lang/String;)Ljava/util/regex/Matcher;");
    uint16_t mMAppT = cw.addMember(CP_Methodref, "java/util/regex/Matcher", "appendTail", "(Ljava/lang/StringBuilder;)Ljava/lang/StringBuilder;");
    uint16_t mMQuoteR = cw.addMember(CP_Methodref, "java/util/regex/Matcher", "quoteReplacement", "(Ljava/lang/String;)Ljava/lang/String;");
    uint16_t mSbInit = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "<init>", "()V");
    uint16_t mSbStr = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "toString", "()Ljava/lang/String;");
    uint16_t fPatCi = cw.addMember(CP_Fieldref, "java/util/regex/Pattern", "CASE_INSENSITIVE", "I");
    uint16_t fPatDot = cw.addMember(CP_Fieldref, "java/util/regex/Pattern", "DOTALL", "I");
    uint16_t mhLmf = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                                        "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/CallSite;"));
    uint16_t mtToIntSam = cw.addMethodType("(Ljava/lang/Object;)I");
    uint16_t mtToIntInst = cw.addMethodType("(Ljava/lang/String;)I");
    uint16_t mhStrLen = cw.addMethodHandle(5, mStrLen);
    uint16_t bsmLen = cw.addBootstrapMethod(mhLmf, {mtToIntSam, mhStrLen, mtToIntInst});
    uint16_t indyLen = cw.addInvokeDynamic(bsmLen, "applyAsInt", "()Ljava/util/function/ToIntFunction;");
    uint16_t sPear = cw.addString("pear"), sFig = cw.addString("fig"), sAnt = cw.addString("ant"), sKiwi = cw.addString("kiwi");
    uint16_t sRxFlags = cw.addString("foo.bar"), sInFlags = cw.addString("FOO\nBAR");
    uint16_t sLit = cw.addString("a.b[c]+(d)"), sNonLit = cw.addString("axbc");
    uint16_t sNamedRx = cw.addString("(?<k>[a-z]+)=(?<v>[0-9]+)"), sNamedIn = cw.addString("x=10, y=20");
    uint16_t sK = cw.addString("k"), sV = cw.addString("v"), sX = cw.addString("x"), s10 = cw.addString("10");
    uint16_t sRepl = cw.addString("[${k}:${v}]"), sAppExp = cw.addString("[x:10], [y:20]");
    uint16_t sQrIn = cw.addString("$1\\a"), sQrExp = cw.addString("\\$1\\\\a");
    {
      ByteBuf c;
      c.put({0x03, 0x3b});  // acc = 0

      // 1) Comparator: nullsFirst(comparingInt(String::length).thenComparing(naturalOrder().reversed()))
      // Input: ["pear", null, "fig", "ant", "kiwi"] -> Expected: [null, "fig", "ant", "pear", "kiwi"]
      // ("fig" & "ant" len 3, reversed alpha -> "fig" before "ant"; "pear" & "kiwi" len 4 -> "pear" before "kiwi"!)
      c.op2(0xbb, cAl);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x4c});  // loc 1 = list
      for (uint16_t si : {sPear, (uint16_t)0, sFig, sAnt, sKiwi}) {
        c.put({0x2b});
        if (si)
          c.op2(0x13, si);
        else
          c.put({0x01});
        c.op2(0xb6, mAlAdd);
        c.put({0x57});
      }
      c.put({0x2b});
      c.op2(0xba, indyLen);
      c.put({0, 0});
      c.op2(0xb8, mCmpInt);
      c.op2(0xb8, mCmpNat);
      c.op2(0xb9, mCmpRev);
      c.put({1, 0});
      c.op2(0xb9, mCmpThen);
      c.put({2, 0});
      c.op2(0xb8, mCmpNullF);
      c.op2(0xb6, mAlSort);
      // Verify list[0]==null, list[1]=="fig", list[2]=="ant", list[3]=="pear" -> +30
      c.put({0x2b, 0x03});
      c.op2(0xb6, mAlGet);
      c.put({0xc7, 0x00, 0x08, 0x1a, 0x10, 10, 0x60, 0x3b});
      c.put({0x2b, 0x04});
      c.op2(0xb6, mAlGet);
      c.op2(0x13, sFig);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2b, 0x06});
      c.op2(0xb6, mAlGet);
      c.op2(0x13, sPear);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // 2) Pattern.compile("foo.bar", CASE_INSENSITIVE | DOTALL) matches "FOO\nBAR" -> +15 (45)
      c.op2(0x13, sRxFlags);
      c.op2(0xb2, fPatCi);
      c.op2(0xb2, fPatDot);
      c.put({0x80});
      c.op2(0xb8, mPatComp);
      c.op2(0x13, sInFlags);
      c.op2(0xb6, mPatMatch);
      c.op2(0xb6, mMMatches);
      c.put({0x10, 15, 0x68, 0x1a, 0x60, 0x3b});

      // 3) Pattern.quote("a.b[c]+(d)") matches literal, NOT "axbc" -> +15 (60)
      c.op2(0x13, sLit);
      c.op2(0xb8, mPatQuote);
      c.put({0x03});
      c.op2(0xb8, mPatComp);
      c.put({0x4d, 0x2c});
      c.op2(0x13, sLit);
      c.op2(0xb6, mPatMatch);
      c.op2(0xb6, mMMatches);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2c});
      c.op2(0x13, sNonLit);
      c.op2(0xb6, mPatMatch);
      c.op2(0xb6, mMMatches);
      c.put({0x9a, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});

      // 4) Named groups (?<k>[a-z]+)=(?<v>[0-9]+) + appendReplacement/appendTail + quoteReplacement -> +40 (100)
      c.op2(0x13, sNamedRx);
      c.put({0x03});
      c.op2(0xb8, mPatComp);
      c.op2(0x13, sNamedIn);
      c.op2(0xb6, mPatMatch);
      c.put({0x4e});  // loc 3 = matcher
      c.op2(0xbb, cSb);
      c.put({0x59});
      c.op2(0xb7, mSbInit);
      c.put({0x3a, 4});  // loc 4 = sb
      // First match: group("k")=="x", group("v")=="10" -> +15
      c.put({0x2d});
      c.op2(0xb6, mMFind);
      c.put({0x57, 0x2d});
      c.op2(0x13, sK);
      c.op2(0xb6, mMGrpS);
      c.op2(0x13, sX);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 8, 0x68, 0x1a, 0x60, 0x3b});
      c.put({0x2d});
      c.op2(0x13, sV);
      c.op2(0xb6, mMGrpS);
      c.op2(0x13, s10);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 7, 0x68, 0x1a, 0x60, 0x3b});
      // appendReplacement for match 1, find match 2 + appendReplacement, appendTail -> "[x:10], [y:20]" -> +15
      c.put({0x2d, 0x19, 4});
      c.op2(0x13, sRepl);
      c.op2(0xb6, mMAppR);
      c.put({0x57, 0x2d});
      c.op2(0xb6, mMFind);
      c.put({0x57, 0x2d, 0x19, 4});
      c.op2(0x13, sRepl);
      c.op2(0xb6, mMAppR);
      c.put({0x57, 0x2d, 0x19, 4});
      c.op2(0xb6, mMAppT);
      c.op2(0xb6, mSbStr);
      c.op2(0x13, sAppExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 15, 0x68, 0x1a, 0x60, 0x3b});
      // Matcher.quoteReplacement("$1\\a") == "\\$1\\\\a" -> +10
      c.op2(0x13, sQrIn);
      c.op2(0xb8, mMQuoteR);
      c.op2(0x13, sQrExp);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 6, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL CmpRegexTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("CmpRegexTest"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // C8. Logger/Level/Handler, StringBuffer, StrictMath, Date/Calendar/SimpleDateFormat, Charset
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    // Custom Handler subclass counting published records
    {
      ClassWriter hw("CountHandler", "java/util/logging/Handler");
      uint16_t mSupInit = hw.addMember(CP_Methodref, "java/util/logging/Handler", "<init>", "()V");
      uint16_t fCnt = hw.addMember(CP_Fieldref, "CountHandler", "count", "I");
      hw.addField(0x0001, "count", "I");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, mSupInit);
        c.put({0xb1});
        hw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0x2a, 0x59});
        c.op2(0xb4, fCnt);
        c.put({0x04, 0x60});
        c.op2(0xb5, fCnt);
        c.put({0xb1});
        hw.addMethod(0x0001, "publish", "(Ljava/util/logging/LogRecord;)V", 3, 2, std::move(c.b));
      }
      auto b = hw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL CountHandler load\n"), 1;
    }

    ClassWriter cw("StdlibMisc3Test");
    uint16_t cH = cw.addClass("CountHandler"), cSbuf = cw.addClass("java/lang/StringBuffer");
    uint16_t cCal = cw.addClass("java/util/GregorianCalendar"), cSdf = cw.addClass("java/text/SimpleDateFormat");
    uint16_t cPe = cw.addClass("java/text/ParseException"), cUce = cw.addClass("java/nio/charset/UnsupportedCharsetException");
    uint16_t fHCnt = cw.addMember(CP_Fieldref, "CountHandler", "count", "I");
    uint16_t fLvlFine = cw.addMember(CP_Fieldref, "java/util/logging/Level", "FINE", "Ljava/util/logging/Level;");
    uint16_t fSmPi = cw.addMember(CP_Fieldref, "java/lang/StrictMath", "PI", "D");
    uint16_t fCalFeb = cw.addMember(CP_Fieldref, "java/util/Calendar", "FEBRUARY", "I");
    uint16_t fCalDom = cw.addMember(CP_Fieldref, "java/util/Calendar", "DAY_OF_MONTH", "I");
    uint16_t mHInit = cw.addMember(CP_Methodref, "CountHandler", "<init>", "()V");
    uint16_t mLogGet = cw.addMember(CP_Methodref, "java/util/logging/Logger", "getLogger", "(Ljava/lang/String;)Ljava/util/logging/Logger;");
    uint16_t mLogSetL = cw.addMember(CP_Methodref, "java/util/logging/Logger", "setLevel", "(Ljava/util/logging/Level;)V");
    uint16_t mLogUseP = cw.addMember(CP_Methodref, "java/util/logging/Logger", "setUseParentHandlers", "(Z)V");
    uint16_t mLogAddH = cw.addMember(CP_Methodref, "java/util/logging/Logger", "addHandler", "(Ljava/util/logging/Handler;)V");
    uint16_t mLogRemH = cw.addMember(CP_Methodref, "java/util/logging/Logger", "removeHandler", "(Ljava/util/logging/Handler;)V");
    uint16_t mLogInfo = cw.addMember(CP_Methodref, "java/util/logging/Logger", "info", "(Ljava/lang/String;)V");
    uint16_t mLogFine = cw.addMember(CP_Methodref, "java/util/logging/Logger", "fine", "(Ljava/lang/String;)V");
    uint16_t mLogFiner = cw.addMember(CP_Methodref, "java/util/logging/Logger", "finer", "(Ljava/lang/String;)V");
    uint16_t mSbufInit = cw.addMember(CP_Methodref, "java/lang/StringBuffer", "<init>", "()V");
    uint16_t mSbufApp = cw.addMember(CP_Methodref, "java/lang/StringBuffer", "append", "(Ljava/lang/String;)Ljava/lang/StringBuffer;");
    uint16_t mSbufRev = cw.addMember(CP_Methodref, "java/lang/StringBuffer", "reverse", "()Ljava/lang/StringBuffer;");
    uint16_t mSbufStr = cw.addMember(CP_Methodref, "java/lang/StringBuffer", "toString", "()Ljava/lang/String;");
    uint16_t mGetCls = cw.addMember(CP_Methodref, "java/lang/Object", "getClass", "()Ljava/lang/Class;");
    uint16_t mSmHyp = cw.addMember(CP_Methodref, "java/lang/StrictMath", "hypot", "(DD)D");
    uint16_t mSmCbrt = cw.addMember(CP_Methodref, "java/lang/StrictMath", "cbrt", "(D)D");
    uint16_t mSmFdiv = cw.addMember(CP_Methodref, "java/lang/StrictMath", "floorDiv", "(II)I");
    uint16_t mCalInit = cw.addMember(CP_Methodref, "java/util/GregorianCalendar", "<init>", "(III)V");
    uint16_t mCalLeap = cw.addMember(CP_Methodref, "java/util/GregorianCalendar", "isLeapYear", "(I)Z");
    uint16_t mCalAdd = cw.addMember(CP_Methodref, "java/util/GregorianCalendar", "add", "(II)V");
    uint16_t mCalTime = cw.addMember(CP_Methodref, "java/util/GregorianCalendar", "getTime", "()Ljava/util/Date;");
    uint16_t mSdfInit = cw.addMember(CP_Methodref, "java/text/SimpleDateFormat", "<init>", "(Ljava/lang/String;)V");
    uint16_t mSdfFmt = cw.addMember(CP_Methodref, "java/text/SimpleDateFormat", "format", "(Ljava/util/Date;)Ljava/lang/String;");
    uint16_t mSdfParse = cw.addMember(CP_Methodref, "java/text/SimpleDateFormat", "parse", "(Ljava/lang/String;)Ljava/util/Date;");
    uint16_t mDateEq = cw.addMember(CP_Methodref, "java/util/Date", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mCsForName = cw.addMember(CP_Methodref, "java/nio/charset/Charset", "forName", "(Ljava/lang/String;)Ljava/nio/charset/Charset;");
    uint16_t mCsName = cw.addMember(CP_Methodref, "java/nio/charset/Charset", "name", "()Ljava/lang/String;");
    uint16_t mCsEnc = cw.addMember(CP_Methodref, "java/nio/charset/Charset", "encode", "(Ljava/lang/String;)Ljava/nio/ByteBuffer;");
    uint16_t mCsDec = cw.addMember(CP_Methodref, "java/nio/charset/Charset", "decode", "(Ljava/nio/ByteBuffer;)Ljava/nio/CharBuffer;");
    uint16_t mCbStr = cw.addMember(CP_Methodref, "java/nio/CharBuffer", "toString", "()Ljava/lang/String;");
    uint16_t mBbRem = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "remaining", "()I");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t sLogN = cw.addString("app.c3"), sM1 = cw.addString("m1");
    uint16_t sAbc = cw.addString("abc"), sCba = cw.addString("cba");
    uint16_t sPat = cw.addString("yyyy-MM-dd"), sLeap = cw.addString("2024-02-29"), sBadD = cw.addString("nope");
    uint16_t sUtf16 = cw.addString("UTF-16BE"), sUtf16Up = cw.addString("UTF-16BE"), sAb = cw.addString("AB"), sBadCs = cw.addString("NO-SUCH-CS");
    uint16_t kD2 = cw.addDouble(2.0), kD3 = cw.addDouble(3.0), kD4 = cw.addDouble(4.0), kD5 = cw.addDouble(5.0), kD8 = cw.addDouble(8.0);
    {
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x03, 0x3b});

      // 1) Logger + CountHandler + Level.FINE -> info & fine delivered (2), finer skipped -> +20
      c.op2(0x13, sLogN);
      c.op2(0xb8, mLogGet);
      c.put({0x4c});  // loc 1 = logger
      c.op2(0xbb, cH);
      c.put({0x59});
      c.op2(0xb7, mHInit);
      c.put({0x4d});  // loc 2 = handler
      c.put({0x2b, 0x03});
      c.op2(0xb6, mLogUseP);
      c.put({0x2b});
      c.op2(0xb2, fLvlFine);
      c.op2(0xb6, mLogSetL);
      c.put({0x2b, 0x2c});
      c.op2(0xb6, mLogAddH);
      c.put({0x2b});
      c.op2(0x13, sM1);
      c.op2(0xb6, mLogInfo);
      c.put({0x2b});
      c.op2(0x13, sM1);
      c.op2(0xb6, mLogFine);
      c.put({0x2b});
      c.op2(0x13, sM1);
      c.op2(0xb6, mLogFiner);
      c.put({0x2b, 0x2c});
      c.op2(0xb6, mLogRemH);
      c.put({0x2c});
      c.op2(0xb4, fHCnt);
      c.put({0x05, 0xa0, 0x00, 0x08, 0x1a, 0x10, 20, 0x60, 0x3b});

      // 2) StringBuffer: getClass()==StringBuffer.class & append/reverse=="cba" -> +15 (35)
      c.op2(0xbb, cSbuf);
      c.put({0x59});
      c.op2(0xb7, mSbufInit);
      c.put({0x4e, 0x2d});
      c.op2(0xb6, mGetCls);
      c.op2(0x13, cSbuf);
      c.put({0xa6, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.put({0x2d});
      c.op2(0x13, sAbc);
      c.op2(0xb6, mSbufApp);
      c.op2(0xb6, mSbufRev);
      c.op2(0xb6, mSbufStr);
      c.op2(0x13, sCba);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});

      // 3) StrictMath: PI > 3.0, hypot(3,4)==5.0, cbrt(27)==3.0, floorDiv(-7,2)==-4 -> +20 (55)
      c.op2(0xb2, fSmPi);
      c.op2(0x14, kD3);
      c.put({0x97, 0x9e, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x14, kD3);
      c.op2(0x14, kD4);
      c.op2(0xb8, mSmHyp);
      c.op2(0x14, kD5);
      c.put({0x97, 0x9a, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.op2(0x14, kD8);
      c.op2(0xb8, mSmCbrt);
      c.op2(0x14, kD2);
      c.put({0x97, 0x9a, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});
      c.put({0x10, (uint8_t)(int8_t)-7, 0x05});
      c.op2(0xb8, mSmFdiv);
      c.put({0x10, (uint8_t)(int8_t)-4, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});

      // 4) GregorianCalendar(2024, FEB, 28) + isLeapYear(2024) + add(DOM, 1) -> SimpleDateFormat "2024-02-29" round-trip + ParseException -> +25 (80)
      c.op2(0xbb, cCal);
      c.put({0x59, 0x11, 0x07, 0xe8});  // 2024
      c.op2(0xb2, fCalFeb);
      c.put({0x10, 28});
      c.op2(0xb7, mCalInit);
      c.put({0x3a, 4, 0x19, 4, 0x11, 0x07, 0xe8});
      c.op2(0xb6, mCalLeap);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x19, 4});
      c.op2(0xb2, fCalDom);
      c.put({0x04});
      c.op2(0xb6, mCalAdd);
      c.put({0x19, 4});
      c.op2(0xb6, mCalTime);
      c.put({0x3a, 5});  // loc 5 = Date
      c.op2(0xbb, cSdf);
      c.put({0x59});
      c.op2(0x13, sPat);
      c.op2(0xb7, mSdfInit);
      c.put({0x3a, 6, 0x19, 6, 0x19, 5});
      c.op2(0xb6, mSdfFmt);
      c.op2(0x13, sLeap);
      c.op2(0xb6, mStrEq);
      c.put({0x10, 10, 0x68, 0x1a, 0x60, 0x3b});  // +10
      c.put({0x19, 6});
      c.op2(0x13, sLeap);
      c.op2(0xb6, mSdfParse);
      c.put({0x19, 5});
      c.op2(0xb6, mDateEq);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x19, 6});
      c.op2(0x13, sBadD);
      c.op2(0xb6, mSdfParse);
      c.put({0x57});
      uint16_t e0 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x08});
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x08, 0x60, 0x3b});  // +5
      ex.push_back({t0, e0, h0, cPe});

      // 5) Charset.forName("UTF-16BE") encode("AB") -> 4 bytes -> decode -> "AB" + UnsupportedCharsetException -> +20 (100)
      c.op2(0x13, sUtf16);
      c.op2(0xb8, mCsForName);
      c.put({0x3a, 7, 0x19, 7});
      c.op2(0xb6, mCsName);
      c.op2(0x13, sUtf16Up);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      c.put({0x19, 7});
      c.op2(0x13, sAb);
      c.op2(0xb6, mCsEnc);
      c.put({0x59});
      c.op2(0xb6, mBbRem);
      c.put({0x07, 0xa0, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5 (4 bytes)
      c.put({0x19, 7, 0x5f});
      c.op2(0xb6, mCsDec);
      c.op2(0xb6, mCbStr);
      c.op2(0x13, sAb);
      c.op2(0xb6, mStrEq);
      c.put({0x99, 0x00, 0x07, 0x1a, 0x08, 0x60, 0x3b});  // +5
      uint16_t t1 = (uint16_t)c.b.size();
      c.op2(0x13, sBadCs);
      c.op2(0xb8, mCsForName);
      c.put({0x57});
      uint16_t e1 = (uint16_t)c.b.size();
      c.put({0xa7, 0x00, 0x08});
      uint16_t h1 = (uint16_t)c.b.size();
      c.put({0x57, 0x1a, 0x08, 0x60, 0x3b});  // +5
      ex.push_back({t1, e1, h1, cUce});

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 9, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL StdlibMisc3Test load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("StdlibMisc3Test"), "run", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  return 0;
}

// Regression & verification tests for String/StringBuilder/HashMap fast paths, strided & bit-shift BCE,
// dominator-tree non-null propagation, dynamic-length small array bump-alloc, FP/>6-arg callJitFn,
// and direct/CHA/inline fast paths inside try blocks.
__attribute__((noinline, cold)) static int runJvmGapOptTests(bool verifyIr, bool dumpIr) {
  auto runInterpAndJit = [&](JvmRuntime& rt, JClass* cls, const char* mn, const char* md, int32_t expected) -> bool {
    JMethod* m = rt.findMethod(cls, mn, md);
    if (!m || !m->jitFn)
      return fprintf(stderr, "FAIL %s.%s not JIT-compiled\n", cls->name.c_str(), mn), false;
    bool sv = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *cls, *m, {}).i();
    rt.jitEnabled = sv;
    int32_t jv = (int32_t)((intptr_t (*)())m->jitFn)();
    if (iv != expected || jv != expected)
      return fprintf(stderr, "FAIL %s.%s: interp=%d jit=%d expected=%d\n", cls->name.c_str(), mn, iv, jv, expected), false;
    return true;
  };
  // 1. Cached String.hashCode + inline String.charAt/equals + StringBuilder.append(char)/setLength + Compact HashMap
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("GapStrHmTest", "java/lang/Object");
    uint16_t sHello = cw.addString("hello"), sWorld = cw.addString("world"), sHell = cw.addString("hell"), sEmpty = cw.addString("");
    uint16_t sKey1 = cw.addString("alpha"), sKey2 = cw.addString("beta"), sMiss = cw.addString("gamma"), sSub = cw.addString("xxalphayy");
    uint16_t cStr = cw.addClass("java/lang/String"), cSb = cw.addClass("java/lang/StringBuilder"), cHm = cw.addClass("java/util/HashMap");
    uint16_t cSioobe = cw.addClass("java/lang/StringIndexOutOfBoundsException");
    uint16_t mStrInit = cw.addMember(CP_Methodref, "java/lang/String", "<init>", "(Ljava/lang/String;)V");
    uint16_t mStrHash = cw.addMember(CP_Methodref, "java/lang/String", "hashCode", "()I");
    uint16_t mStrCharAt = cw.addMember(CP_Methodref, "java/lang/String", "charAt", "(I)C");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mStrSub = cw.addMember(CP_Methodref, "java/lang/String", "substring", "(II)Ljava/lang/String;");
    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mSbInit = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "<init>", "()V");
    uint16_t mSbAppC = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(C)Ljava/lang/StringBuilder;");
    uint16_t mSbLen = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "length", "()I");
    uint16_t mSbSetLen = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "setLength", "(I)V");
    uint16_t mSbCharAt = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "charAt", "(I)C");
    uint16_t mSbToStr = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "toString", "()Ljava/lang/String;");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t mHmPut = cw.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmGet = cw.addMember(CP_Methodref, "java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmRem = cw.addMember(CP_Methodref, "java/util/HashMap", "remove", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmSize = cw.addMember(CP_Methodref, "java/util/HashMap", "size", "()I");
    uint16_t mHmEmpty = cw.addMember(CP_Methodref, "java/util/HashMap", "isEmpty", "()Z");
    uint16_t mMapGet = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mMapSize = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "size", "()I");
    {
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      // loc0=score, loc1=s1("hello"), loc2=sBox(new String("hello")), loc3=sb, loc4=hm, loc5=i
      c.put({0x03, 0x3b});  // score = 0
      c.op2(0x13, sHello);
      c.put({0x4c});  // loc1 = "hello"
      c.op2(0xbb, cStr);
      c.put({0x59, 0x2b});
      c.op2(0xb7, mStrInit);
      c.put({0x4d});  // loc2 = new String("hello") (HK_STRING_BOX)

      // 1a. Cached hashCode: first call computes, second call hits cache; boxed matches flat; empty == 0 -> +10
      c.put({0x2b});
      c.op2(0xb6, mStrHash);
      c.put({0x2b});
      c.op2(0xb6, mStrHash);
      size_t brH1 = c.br(0xa0);
      c.put({0x2b});
      c.op2(0xb6, mStrHash);
      c.put({0x2c});
      c.op2(0xb6, mStrHash);
      size_t brH2 = c.br(0xa0);
      c.op2(0x13, sEmpty);
      c.op2(0xb6, mStrHash);
      size_t brH3 = c.br(0x9a);
      c.put({0x84, 0, 10});
      c.patchBr(brH1, c.b.size());
      c.patchBr(brH2, c.b.size());
      c.patchBr(brH3, c.b.size());

      // 1b. Inline charAt: sum("hello") == 532, sBox.charAt(1) == 'e' (101), OOB throws SIOOBE -> +15
      c.put({0x03, 0x36, 6, 0x03, 0x36, 5});  // loc6=sum=0, loc5=i=0
      size_t lpC = c.b.size();
      c.put({0x15, 5, 0x08});  // i < 5
      size_t brCE = c.br(0xa2);
      c.put({0x15, 6, 0x2b, 0x15, 5});
      c.op2(0xb6, mStrCharAt);
      c.put({0x60, 0x36, 6, 0x84, 5, 1});
      c.patchBr(c.br(0xa7), lpC);
      c.patchBr(brCE, c.b.size());
      c.put({0x15, 6, 0x11, 0x02, 0x14});  // 532
      size_t brC1 = c.br(0xa0);
      c.put({0x2c, 0x04});
      c.op2(0xb6, mStrCharAt);
      c.put({0x10, 'e'});
      size_t brC2 = c.br(0xa0);
      c.put({0x84, 0, 10});
      c.patchBr(brC1, c.b.size());
      c.patchBr(brC2, c.b.size());
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x2b, 0x10, 99});
      c.op2(0xb6, mStrCharAt);
      c.put({0x57});
      uint16_t e0 = (uint16_t)c.b.size();
      size_t brC3 = c.br(0xa7);
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x84, 0, 5});
      c.patchBr(brC3, c.b.size());
      ex.push_back({t0, e0, h0, cSioobe});

      // 1c. Inline String.equals: ptr-eq, null, non-String, diff-len, cached-hash-mismatch, equal-boxed -> +20
      c.put({0x2b, 0x2b});
      c.op2(0xb6, mStrEq);  // 1
      c.put({0x2b, 0x01});
      c.op2(0xb6, mStrEq);  // 0
      c.put({0x64});        // 1 - 0 = 1
      c.put({0x2b, 0x04});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mStrEq);  // 0
      c.put({0x64});        // 1
      c.put({0x2b});
      c.op2(0x13, sHell);
      c.op2(0xb6, mStrEq);  // 0
      c.put({0x64});        // 1
      // Pre-hash "world" so both "hello" and "world" have non-zero cached hashes -> fast hash-mismatch reject!
      c.op2(0x13, sWorld);
      c.op2(0xb6, mStrHash);
      c.put({0x57, 0x2b});
      c.op2(0x13, sWorld);
      c.op2(0xb6, mStrEq);  // 0
      c.put({0x64});        // 1
      c.put({0x2b, 0x2c});
      c.op2(0xb6, mStrEq);  // 1 (boxed equals flat)
      c.put({0x60});        // 2
      c.put({0x05});
      size_t brEq = c.br(0xa0);
      c.put({0x84, 0, 20});
      c.patchBr(brEq, c.b.size());

      // 1d. Inline StringBuilder.append(char) across growth (>32), length, charAt, setLength(0), toString -> +20
      c.op2(0xbb, cSb);
      c.put({0x59});
      c.op2(0xb7, mSbInit);
      c.put({0x4e});  // loc3 = sb
      c.put({0x03, 0x36, 5});
      size_t lpSb = c.b.size();
      c.put({0x15, 5, 0x10, 40});
      size_t brSbE = c.br(0xa2);
      c.put({0x2d, 0x10, 'a', 0x15, 5, 0x10, 26, 0x70, 0x60, 0x92});
      c.op2(0xb6, mSbAppC);
      c.put({0x57, 0x84, 5, 1});
      c.patchBr(c.br(0xa7), lpSb);
      c.patchBr(brSbE, c.b.size());
      c.put({0x2d});
      c.op2(0xb6, mSbLen);
      c.put({0x10, 40});
      size_t brSb1 = c.br(0xa0);
      c.put({0x2d, 0x10, 26});
      c.op2(0xb6, mSbCharAt);
      c.put({0x10, 'a'});
      size_t brSb2 = c.br(0xa0);
      c.put({0x2d, 0x03});
      c.op2(0xb6, mSbSetLen);  // setLength(0) fast path
      c.put({0x2d, 0x10, 'Z'});
      c.op2(0xb6, mSbAppC);
      c.op2(0xb6, mSbToStr);
      c.put({0x03});
      c.op2(0xb6, mStrCharAt);
      c.put({0x10, 'Z'});
      size_t brSb3 = c.br(0xa0);
      c.put({0x84, 0, 20});
      c.patchBr(brSb1, c.b.size());
      c.patchBr(brSb2, c.b.size());
      c.patchBr(brSb3, c.b.size());

      // 1e. Compact HashMap + inline HashMap.get / Map.get / size / isEmpty / tombstone / Integer keys -> +35 (total 100)
      c.op2(0xbb, cHm);
      c.put({0x59});
      c.op2(0xb7, mHmInit);
      c.put({0x3a, 4});  // loc4 = hm
      c.put({0x19, 4});
      c.op2(0xb6, mHmEmpty);  // 1
      size_t brHm0 = c.br(0x99);
      c.put({0x19, 4});
      c.op2(0x13, sKey1);
      c.put({0x10, 11});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      c.put({0x19, 4});
      c.op2(0x13, sKey2);
      c.put({0x10, 22});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      c.put({0x19, 4, 0x11, 0x01, 0xf4});  // key = Integer.valueOf(500) (uncached)
      c.op2(0xb8, mIntVal);
      c.put({0x10, 33});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      c.put({0x19, 4, 0x01, 0x10, 44});  // null key -> 44
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      // Get via pointer-equal cached-hash String key (11)
      c.put({0x19, 4});
      c.op2(0x13, sKey1);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      // Get via fresh substring("xxalphayy", 2, 7) == "alpha" (11)
      c.put({0x19, 4});
      c.op2(0x13, sSub);
      c.put({0x05, 0x10, 7});
      c.op2(0xb6, mStrSub);
      c.op2(0xb9, mMapGet);
      c.put({0x02, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60});  // 22
      // Get via fresh Integer.valueOf(500) (33)
      c.put({0x19, 4, 0x11, 0x01, 0xf4});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60});  // 55
      // Get via null key (44)
      c.put({0x19, 4, 0x01});
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x36, 6});  // loc6 = 99
      // Miss returns null
      c.put({0x19, 4});
      c.op2(0x13, sMiss);
      c.op2(0xb6, mHmGet);
      size_t brHmMiss = c.br(0xc7);
      // Remove "beta" (tombstone), verify size() == 3 via HashMap.size and Map.size
      c.put({0x19, 4});
      c.op2(0x13, sKey2);
      c.op2(0xb6, mHmRem);
      c.put({0x57, 0x15, 6, 0x19, 4});
      c.op2(0xb6, mHmSize);
      c.put({0x19, 4});
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00, 0x60});  // 6
      c.put({0x60});              // 99 + 6 = 105
      c.put({0x10, 105});
      size_t brHmVal = c.br(0xa0);
      c.put({0x84, 0, 35});
      c.patchBr(brHm0, c.b.size());
      c.patchBr(brHmMiss, c.b.size());
      c.patchBr(brHmVal, c.b.size());

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "run", "()I", 10, 8, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapStrHmTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (!runInterpAndJit(rt, rt.findClass("GapStrHmTest"), "run", "()I", 100))
      return 1;
    // Also verify cached hash was actually stored on interned "hello"
    JHeader* hStr = jvmInternString("hello");
    if (*(const int32_t*)(hStr + 1) != 99162322)
      return fprintf(stderr, "FAIL cached String hash: got=%d expected=99162322\n", *(const int32_t*)(hStr + 1)), 1;
    gHeap.freeAll();
  }

  // 2. Broadened BCE: bit-sieve (flags[j >>> 5] |= 1 << (j & 31) with dup2 & j += i),
  //    strided upward/downward (i += step, i -= step), and left-shifted (a[i << 1], a[(i << 1) + 1]).
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("GapBceTest", "java/lang/Object");
    uint16_t cAioobe = cw.addClass("java/lang/ArrayIndexOutOfBoundsException");
    uint16_t mScaled = cw.addMember(CP_Methodref, "GapBceTest", "scaledSum", "([DI)D");
    {  // bitSieve(int n) -> count primes < n using int[] bitset & strided inner loop
      ByteBuf c;
      // loc0=n, loc1=flags(int[]), loc2=i, loc3=j, loc4=cnt
      c.put({0x1a, 0x08, 0x7c, 0x04, 0x60, 0xbc, 10, 0x4c});  // flags = new int[(n >>> 5) + 1]
      c.put({0x03, 0x36, 4, 0x05, 0x3d});                     // cnt = 0; i = 2
      size_t lpOut = c.b.size();
      c.put({0x1c, 0x1a});
      size_t brOut = c.br(0xa2);  // if i >= n exit
      // if ((flags[i >>> 5] & (1 << (i & 31))) == 0)
      c.put({0x2b, 0x1c, 0x08, 0x7c, 0x2e, 0x04, 0x1c, 0x10, 31, 0x7e, 0x78, 0x7e});
      size_t brComp = c.br(0x9a);
      c.put({0x84, 4, 1});              // cnt++
      c.put({0x1c, 0x1c, 0x60, 0x3e});  // j = i + i
      size_t lpIn = c.b.size();
      c.put({0x1d, 0x1a});
      size_t brIn = c.br(0xa2);  // if j >= n break
      // flags[j >>> 5] |= 1 << (j & 31)  (uses dup2!)
      c.put({0x2b, 0x1d, 0x08, 0x7c, 0x5c, 0x2e, 0x04, 0x1d, 0x10, 31, 0x7e, 0x78, 0x80, 0x4f});
      c.put({0x1d, 0x1c, 0x60, 0x3e});  // j += i
      c.patchBr(c.br(0xa7), lpIn);
      c.patchBr(brIn, c.b.size());
      c.patchBr(brComp, c.b.size());
      c.put({0x84, 2, 1});  // i++
      c.patchBr(c.br(0xa7), lpOut);
      c.patchBr(brOut, c.b.size());
      c.put({0x15, 4, 0xac});
      cw.addMethod(0x0009, "bitSieve", "(I)I", 6, 5, std::move(c.b));
    }
    {  // stridedSum(int[] a, int step) -> upward (i += step) + downward (i -= step)
      ByteBuf c;
      // loc0=a, loc1=step, loc2=sum, loc3=i
      c.put({0x03, 0x3d, 0x03, 0x3e});
      size_t lp1 = c.b.size();
      c.put({0x1d, 0x2a, 0xbe});
      size_t br1 = c.br(0xa2);
      c.put({0x1c, 0x2a, 0x1d, 0x2e, 0x60, 0x3d});
      c.put({0x1d, 0x1b, 0x60, 0x3e});  // i += step
      c.patchBr(c.br(0xa7), lp1);
      c.patchBr(br1, c.b.size());
      c.put({0x2a, 0xbe, 0x04, 0x64, 0x3e});  // i = a.length - 1
      size_t lp2 = c.b.size();
      c.put({0x1d});
      size_t br2 = c.br(0x9b);  // if i < 0 break
      c.put({0x1c, 0x2a, 0x1d, 0x2e, 0x60, 0x3d});
      c.put({0x1d, 0x1b, 0x64, 0x3e});  // i -= step
      c.patchBr(c.br(0xa7), lp2);
      c.patchBr(br2, c.b.size());
      c.put({0x1c, 0xac});
      cw.addMethod(0x0009, "stridedSum", "([II)I", 5, 4, std::move(c.b));
    }
    {  // scaledSum(double[] a, int n) -> sum_{i=0..n-1} (a[i << 1] + a[(i << 1) + 1])
      ByteBuf c;
      // loc0=a, loc1=n, loc2..3=sum(double), loc4=i
      c.put({0x0e, 0x49, 0x03, 0x36, 4});
      size_t lp = c.b.size();
      c.put({0x15, 4, 0x1b});
      size_t br = c.br(0xa2);
      c.put({0x28, 0x2a, 0x15, 4, 0x04, 0x78, 0x31, 0x63});        // sum += a[i << 1]
      c.put({0x2a, 0x15, 4, 0x04, 0x78, 0x04, 0x60, 0x31, 0x63});  // sum += a[(i << 1) + 1]
      c.put({0x49, 0x84, 4, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(br, c.b.size());
      c.put({0x28, 0xaf});
      cw.addMethod(0x0009, "scaledSum", "([DI)D", 6, 5, std::move(c.b));
    }
    {  // oobGuardTest(): verify scaledSum on too-short array still throws AIOOBE!
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x07, 0xbc, 7, 0x4b});  // double[4]
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x2a, 0x06});  // n = 3 -> accesses index 5 >= 4!
      c.op2(0xb8, mScaled);
      c.put({0x58, 0x03, 0xac});
      uint16_t e0 = (uint16_t)c.b.size();
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x10, 77, 0xac});
      ex.push_back({t0, e0, h0, cAioobe});
      cw.addMethod(0x0009, "oobGuardTest", "()I", 4, 2, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapBceTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (jit.bceLoopCount < 4)
      return fprintf(stderr, "FAIL GapBceTest: expected bceLoopCount >= 4, got %u\n", jit.bceLoopCount), 1;
    JClass* gc = rt.findClass("GapBceTest");
    // bitSieve(1000) == 168 primes
    {
      JMethod* m = rt.findMethod(gc, "bitSieve", "(I)I");
      bool sv = rt.jitEnabled;
      rt.jitEnabled = false;
      int32_t iv = interpret(rt, *gc, *m, {JVal::ofInt(1000)}).i();
      rt.jitEnabled = sv;
      int32_t jv = (int32_t)((intptr_t (*)(intptr_t))m->jitFn)(1000);
      if (iv != 168 || jv != 168)
        return fprintf(stderr, "FAIL bitSieve(1000): interp=%d jit=%d expected=168\n", iv, jv), 1;
    }
    // stridedSum
    {
      void* arr = jvmNewArray(10, 30);
      int32_t* p = (int32_t*)((JHeader*)arr + 1);
      for (int i = 0; i < 30; i++)
        p[i] = i + 1;
      JMethod* m = rt.findMethod(gc, "stridedSum", "([II)I");
      for (int step : {1, 2, 3, 7}) {
        bool sv = rt.jitEnabled;
        rt.jitEnabled = false;
        int32_t iv = interpret(rt, *gc, *m, {JVal::ofRef(arr), JVal::ofInt(step)}).i();
        rt.jitEnabled = sv;
        int32_t jv = (int32_t)((intptr_t (*)(void*, intptr_t))m->jitFn)(arr, step);
        if (iv != jv)
          return fprintf(stderr, "FAIL stridedSum(step=%d): interp=%d jit=%d\n", step, iv, jv), 1;
      }
    }
    // scaledSum
    {
      void* arr = jvmNewArray(7, 20);
      double* p = (double*)((JHeader*)arr + 1);
      for (int i = 0; i < 20; i++)
        p[i] = (double)(i + 1) * 0.5;
      JMethod* m = rt.findMethod(gc, "scaledSum", "([DI)D");
      bool sv = rt.jitEnabled;
      rt.jitEnabled = false;
      double iv = interpret(rt, *gc, *m, {JVal::ofRef(arr), JVal::ofInt(10)}).d();
      rt.jitEnabled = sv;
      double jv = ((double (*)(void*, intptr_t))m->jitFn)(arr, 10);
      if (iv != jv || iv != 105.0)
        return fprintf(stderr, "FAIL scaledSum: interp=%g jit=%g expected=105\n", iv, jv), 1;
    }
    if (!runInterpAndJit(rt, gc, "oobGuardTest", "()I", 77))
      return 1;
    gHeap.freeAll();
  }

  // 3. Dominator/branch-sensitive non-null propagation + dynamic-length small newarray/anewarray
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter nw("GapLLNode", "java/lang/Object");
    nw.addField(0x0001, "val", "I");
    nw.addField(0x0001, "next", "LGapLLNode;");
    uint16_t nfVal = nw.addMember(CP_Fieldref, "GapLLNode", "val", "I");
    uint16_t nfNext = nw.addMember(CP_Fieldref, "GapLLNode", "next", "LGapLLNode;");
    uint16_t objInit = nw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    {
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb7, objInit);
      c.put({0x2a, 0x1b});
      c.op2(0xb5, nfVal);
      c.put({0x2a, 0x2c});
      c.op2(0xb5, nfNext);
      c.put({0xb1});
      nw.addMethod(0x0001, "<init>", "(ILGapLLNode;)V", 3, 3, std::move(c.b));
    }
    auto nb = nw.finish();
    if (!rt.loadBytes(nb.data(), nb.size()))
      return fprintf(stderr, "FAIL GapLLNode load\n"), 1;

    ClassWriter cw("GapDomAllocTest", "java/lang/Object");
    uint16_t cNode = cw.addClass("GapLLNode"), cObj = cw.addClass("java/lang/Object");
    uint16_t cNase = cw.addClass("java/lang/NegativeArraySizeException");
    uint16_t mNodeInit = cw.addMember(CP_Methodref, "GapLLNode", "<init>", "(ILGapLLNode;)V");
    uint16_t fVal = cw.addMember(CP_Fieldref, "GapLLNode", "val", "I");
    uint16_t fNext = cw.addMember(CP_Fieldref, "GapLLNode", "next", "LGapLLNode;");
    uint16_t mWalk = cw.addMember(CP_Methodref, "GapDomAllocTest", "walkAndDom", "(LGapLLNode;[I)I");
    uint16_t mDyn = cw.addMember(CP_Methodref, "GapDomAllocTest", "dynAlloc", "(I)I");
    {  // walkAndDom(GapLLNode head, int[] arr)
      ByteBuf c;
      // Dominator dereference: int sum = arr.length; (proves arr non-null for dominated blocks!)
      c.put({0x2b, 0xbe, 0x3d});  // loc2 = sum = arr.length
      c.put({0x1c});
      size_t brEmpty = c.br(0x9e);            // if sum <= 0 skip
      c.put({0x1c, 0x2b, 0x03, 0x2e, 0x60});  // sum += arr[0] (arr proven non-null by dom!)
      c.put({0x2b, 0x2b, 0xbe, 0x04, 0x64, 0x2e, 0x60, 0x3d});
      c.patchBr(brEmpty, c.b.size());
      // while (head != null) { sum += head.val; head = head.next; }
      size_t lp = c.b.size();
      c.put({0x2a});
      size_t brNull = c.br(0xc6);  // ifnull exit (fallthrough proves head non-null!)
      c.put({0x1c, 0x2a});
      c.op2(0xb4, fVal);
      c.put({0x60, 0x3d, 0x2a});
      c.op2(0xb4, fNext);
      c.put({0x4b});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brNull, c.b.size());
      c.put({0x1c, 0xac});
      cw.addMethod(0x0009, "walkAndDom", "(LGapLLNode;[I)I", 5, 3, std::move(c.b));
    }
    {  // dynAlloc(int n): dynamic-length double[] + Object[] + verify zero-init!
      ByteBuf c;
      // loc0=n, loc1=double[], loc2=Object[], loc3=i, loc4=acc
      c.put({0x1a, 0xbc, 7, 0x4c});  // new double[n]
      c.put({0x1a});
      c.op2(0xbd, cObj);
      c.put({0x4d});  // new Object[n]
      c.put({0x03, 0x36, 4, 0x03, 0x3e});
      size_t lp = c.b.size();
      c.put({0x1d, 0x1a});
      size_t br = c.br(0xa2);
      // Verify a[i] == 0.0 and o[i] == null, then write a[i] = i + 1
      c.put({0x2b, 0x1d, 0x31, 0x0e, 0x97});
      size_t brBadD = c.br(0x9a);
      c.put({0x2c, 0x1d, 0x32});
      size_t brBadO = c.br(0xc7);
      c.put({0x2b, 0x1d, 0x1d, 0x04, 0x60, 0x87, 0x52});
      c.put({0x15, 4, 0x2b, 0x1d, 0x31, 0x8e, 0x60, 0x36, 4});
      c.put({0x84, 3, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brBadD, c.b.size());
      c.patchBr(brBadO, c.b.size());
      c.patchBr(br, c.b.size());
      c.put({0x15, 4, 0x2b, 0xbe, 0x60, 0x2c, 0xbe, 0x60, 0xac});
      cw.addMethod(0x0009, "dynAlloc", "(I)I", 6, 5, std::move(c.b));
    }
    {  // run(): build 5-node list (1..5), test walkAndDom + dynAlloc(0, 1, 3, 16, 62, 128, -1)
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x01, 0x4b, 0x04, 0x3c});  // loc0=head=null, loc1=i=1
      size_t lpN = c.b.size();
      c.put({0x1b, 0x08});
      size_t brN = c.br(0xa3);  // i <= 5
      c.op2(0xbb, cNode);
      c.put({0x59, 0x1b, 0x2a});
      c.op2(0xb7, mNodeInit);
      c.put({0x4b, 0x84, 1, 1});
      c.patchBr(c.br(0xa7), lpN);
      c.patchBr(brN, c.b.size());
      c.put({0x06, 0xbc, 10, 0x4d, 0x2c, 0x03, 0x10, 10, 0x4f, 0x2c, 0x05, 0x10, 20, 0x4f});
      c.put({0x2a, 0x2c});
      c.op2(0xb8, mWalk);  // 3 + 10 + 20 + 15 = 48
      // dynAlloc(0)=0, dynAlloc(1)=3, dynAlloc(3)=12, dynAlloc(16)=168, dynAlloc(62)=2077, dynAlloc(128)=8512
      for (int sz : {0, 1, 3, 16, 62, 128}) {
        c.put({0x11, (uint8_t)(sz >> 8), (uint8_t)(sz & 0xff)});
        c.op2(0xb8, mDyn);
        c.put({0x60});
      }
      c.put({0x3e});  // loc3 = running sum
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x02});
      c.op2(0xb8, mDyn);
      c.put({0x1d, 0x60, 0x3e});
      uint16_t e0 = (uint16_t)c.b.size();
      size_t brOk = c.br(0xa7);
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x1d, 0x10, 50, 0x60, 0x3e});  // caught NASE -> loc3 += 50
      c.patchBr(brOk, c.b.size());
      ex.push_back({t0, e0, h0, cNase});
      c.put({0x1d, 0xac});
      cw.addMethod(0x0009, "run", "()I", 8, 4, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapDomAllocTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    // 48 + 0 + 3 + 12 + 168 + 2077 + 8512 + 50 = 10870
    if (!runInterpAndJit(rt, rt.findClass("GapDomAllocTest"), "run", "()I", 10870))
      return 1;
    gHeap.freeAll();
  }

  // 4. callJitFn with double/float parameters & 8 arguments (verifying jitTramp runs JIT, not interpreter!)
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("GapTrampTest", "java/lang/Object");
    {  // mixFp(double a, float b, double c, int d) -> a * b + c + d
      ByteBuf c;
      // loc0..1=a(D), loc2=b(F), loc3..4=c(D), loc5=d(I)
      c.put({0x26, 0x24, 0x8d, 0x6b, 0x18, 3, 0x63, 0x15, 5, 0x87, 0x63, 0xaf});
      cw.addMethod(0x0009, "mixFp", "(DFDI)D", 6, 6, std::move(c.b));
    }
    {  // fPair(float x, double y) -> (float)(x + y)
      ByteBuf c;
      c.put({0x22, 0x8d, 0x27, 0x63, 0x90, 0xae});
      cw.addMethod(0x0009, "fPair", "(FD)F", 4, 3, std::move(c.b));
    }
    {  // sum8(int a0..a7) -> a0 + 2*a1 + ... + 8*a7
      ByteBuf c;
      c.put({0x1a});
      for (int i = 1; i < 8; i++)
        c.put({0x15, (uint8_t)i, 0x10, (uint8_t)(i + 1), 0x68, 0x60});
      c.put({0xac});
      cw.addMethod(0x0009, "sum8", "(IIIIIIII)I", 4, 8, std::move(c.b));
    }
    {  // mix8(int a0, double d1, float f2, long l3, int a4, double d5, float f6, int a7) -> double
      ByteBuf c;
      // slots: a0=0, d1=1..2, f2=3, l3=4..5, a4=6, d5=7..8, f6=9, a7=10
      c.put({0x1a, 0x87, 0x27, 0x63, 0x25, 0x8d, 0x63, 0x16, 4, 0x8a, 0x63,
             0x15, 6, 0x87, 0x63, 0x18, 7, 0x63, 0x17, 9, 0x8d, 0x63, 0x15, 10, 0x87, 0x63, 0xaf});
      cw.addMethod(0x0009, "mix8", "(IDFJIDFI)D", 6, 11, std::move(c.b));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapTrampTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("GapTrampTest");
    JMethod* mMixFp = rt.findMethod(tc, "mixFp", "(DFDI)D");
    JMethod* mFPair = rt.findMethod(tc, "fPair", "(FD)F");
    JMethod* mSum8 = rt.findMethod(tc, "sum8", "(IIIIIIII)I");
    JMethod* mMix8 = rt.findMethod(tc, "mix8", "(IDFJIDFI)D");
    for (JMethod* m : {mMixFp, mFPair, mSum8, mMix8})
      if (!m || !m->jitFn)
        return fprintf(stderr, "FAIL GapTrampTest: %s missing jitFn\n", m ? m->name.c_str() : "?"), 1;
    {
      std::vector<JVal> a = {JVal::ofDouble(2.5), JVal::ofFloat(4.0f), JVal::ofDouble(1.25), JVal::ofInt(7)};
      JVal jr;
      if (!callJitFn(mMixFp, a, jr) || !mMixFp->jitTramp)
        return fprintf(stderr, "FAIL callJitFn(mixFp) returned false\n"), 1;
      double iv = interpret(rt, *tc, *mMixFp, a).d();
      if (iv != jr.d() || iv != 18.25)
        return fprintf(stderr, "FAIL mixFp: interp=%g jit=%g\n", iv, jr.d()), 1;
    }
    {
      std::vector<JVal> a = {JVal::ofFloat(1.5f), JVal::ofDouble(2.25)};
      JVal jr;
      if (!callJitFn(mFPair, a, jr))
        return fprintf(stderr, "FAIL callJitFn(fPair) returned false\n"), 1;
      float iv = interpret(rt, *tc, *mFPair, a).f();
      if (iv != jr.f() || iv != 3.75f)
        return fprintf(stderr, "FAIL fPair: interp=%g jit=%g\n", iv, jr.f()), 1;
    }
    {
      std::vector<JVal> a = {JVal::ofInt(1), JVal::ofInt(2), JVal::ofInt(3), JVal::ofInt(4),
                             JVal::ofInt(5), JVal::ofInt(6), JVal::ofInt(7), JVal::ofInt(8)};
      JVal jr;
      if (!callJitFn(mSum8, a, jr))
        return fprintf(stderr, "FAIL callJitFn(sum8) returned false\n"), 1;
      int32_t iv = interpret(rt, *tc, *mSum8, a).i();
      if (iv != jr.i() || iv != 204)
        return fprintf(stderr, "FAIL sum8: interp=%d jit=%d\n", iv, jr.i()), 1;
    }
    {
      std::vector<JVal> a = {JVal::ofInt(1), JVal::ofDouble(2.5), JVal::ofFloat(3.5f), JVal::ofLong(4),
                             JVal::ofInt(5), JVal::ofDouble(6.25), JVal::ofFloat(7.75f), JVal::ofInt(8)};
      JVal jr;
      if (!callJitFn(mMix8, a, jr))
        return fprintf(stderr, "FAIL callJitFn(mix8) returned false\n"), 1;
      double iv = interpret(rt, *tc, *mMix8, a).d();
      if (iv != jr.d() || iv != 38.0)
        return fprintf(stderr, "FAIL mix8: interp=%g jit=%g\n", iv, jr.d()), 1;
    }
    gHeap.freeAll();
  }

  // 5. Direct calls, CHA, & inline builtins inside try blocks + accurate exception catching
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("GapTryOptTest", "java/lang/Object");
    uint16_t cIoEx = cw.addClass("java/io/IOException"), cExc = cw.addClass("java/lang/Exception");
    uint16_t cAl = cw.addClass("java/util/ArrayList"), cHm = cw.addClass("java/util/HashMap");
    uint16_t sAbc = cw.addString("abc");
    uint16_t mSq = cw.addMember(CP_Methodref, "GapTryOptTest", "sq", "(I)I");
    uint16_t mSumArr = cw.addMember(CP_Methodref, "GapTryOptTest", "sumArr", "([I)I");
    uint16_t mDiv = cw.addMember(CP_Methodref, "GapTryOptTest", "divUnsafe", "(II)I");
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mAlGet = cw.addMember(CP_Methodref, "java/util/ArrayList", "get", "(I)Ljava/lang/Object;");
    uint16_t mAlItr = cw.addMember(CP_Methodref, "java/util/ArrayList", "iterator", "()Ljava/util/Iterator;");
    uint16_t mItrHas = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "hasNext", "()Z");
    uint16_t mItrNext = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t mHmPut = cw.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmGet = cw.addMember(CP_Methodref, "java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mStrCharAt = cw.addMember(CP_Methodref, "java/lang/String", "charAt", "(I)C");
    {
      ByteBuf c;
      c.put({0x1a, 0x1a, 0x68, 0xac});
      cw.addMethod(0x0009, "sq", "(I)I", 2, 1, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x03, 0x3c, 0x03, 0x3d});
      size_t lp = c.b.size();
      c.put({0x1c, 0x2a, 0xbe});
      size_t br = c.br(0xa2);
      c.put({0x1b, 0x2a, 0x1c, 0x2e, 0x60, 0x3c, 0x84, 2, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(br, c.b.size());
      c.put({0x1b, 0xac});
      cw.addMethod(0x0009, "sumArr", "([I)I", 4, 3, std::move(c.b));
    }
    {
      ByteBuf c;
      c.put({0x1a, 0x1b, 0x6c, 0xac});
      cw.addMethod(0x0009, "divUnsafe", "(II)I", 2, 2, std::move(c.b));
    }
    {  // runTryIo(): try { sq + sumArr + ArrayList/Iterator + HashMap.get } catch (IOException)
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x10, 7});
      c.op2(0xb8, mSq);  // 49
      c.put({0x3b});     // loc0 = 49
      c.put({0x06, 0xbc, 10, 0x4c, 0x2b, 0x03, 0x04, 0x4f, 0x2b, 0x04, 0x05, 0x4f, 0x2b, 0x05, 0x06, 0x4f});
      c.put({0x1a, 0x2b});
      c.op2(0xb8, mSumArr);  // +6 = 55
      c.put({0x60, 0x3b});
      // ArrayList add + iterator loop inside try
      c.op2(0xbb, cAl);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x4d});  // loc2 = al
      for (int v : {10, 20}) {
        c.put({0x2c, 0x10, (uint8_t)v});
        c.op2(0xb8, mIntVal);
        c.op2(0xb6, mAlAdd);
        c.put({0x57});
      }
      c.put({0x2c});
      c.op2(0xb6, mAlItr);
      c.put({0x4e});  // loc3 = it
      size_t lp = c.b.size();
      c.put({0x2d});
      c.op2(0xb9, mItrHas);
      c.put({0x01, 0x00});
      size_t brI = c.br(0x99);
      c.put({0x1a, 0x2d});
      c.op2(0xb9, mItrNext);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x3b});  // +30 = 85
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brI, c.b.size());
      // HashMap put + get inside try
      c.op2(0xbb, cHm);
      c.put({0x59});
      c.op2(0xb7, mHmInit);
      c.put({0x3a, 4, 0x19, 4});
      c.op2(0x13, sAbc);
      c.put({0x10, 15});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57, 0x1a, 0x19, 4});
      c.op2(0x13, sAbc);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0xac});  // 85 + 15 = 100
      uint16_t e0 = (uint16_t)c.b.size();
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x02, 0xac});
      ex.push_back({t0, e0, h0, cIoEx});
      cw.addMethod(0x0009, "runTryIo", "()I", 6, 5, std::move(c.b), std::move(ex));
    }
    {  // runTryCatchAll(): verify inline ArrayList.get(-1), new int[neg], charAt(5), div(10,0) all catch!
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x03, 0x3b});  // score = 0
      c.op2(0xbb, cAl);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x4c});        // loc1 = al
      c.put({0x02, 0x3d});  // loc2 = -1 (dynamic!)
      auto addCatch = [&](auto&& emitTryBody) {
        uint16_t ts = (uint16_t)c.b.size();
        emitTryBody();
        uint16_t te = (uint16_t)c.b.size();
        size_t brSk = c.br(0xa7);
        uint16_t th = (uint16_t)c.b.size();
        c.put({0x57, 0x84, 0, 25});
        c.patchBr(brSk, c.b.size());
        ex.push_back({ts, te, th, cExc});
      };
      addCatch([&] {
        c.put({0x2b, 0x1c});
        c.op2(0xb6, mAlGet);
        c.put({0x57});
      });
      addCatch([&] {
        c.put({0x1c, 0xbc, 10, 0x57});
      });
      addCatch([&] {
        c.op2(0x13, sAbc);
        c.put({0x08});
        c.op2(0xb6, mStrCharAt);
        c.put({0x57});
      });
      addCatch([&] {
        c.put({0x10, 10, 0x03});
        c.op2(0xb8, mDiv);
        c.put({0x57});
      });
      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "runTryCatchAll", "()I", 6, 4, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapTryOptTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("GapTryOptTest");
    JMethod* mSqPtr = rt.findMethod(tc, "sq", "(I)I");
    JMethod* mSumPtr = rt.findMethod(tc, "sumArr", "([I)I");
    JMethod* mDivPtr = rt.findMethod(tc, "divUnsafe", "(II)I");
    if (!mSqPtr->jitNoThrow || mSumPtr->jitNoThrow || !mSumPtr->jitOnlyRtThrow || mDivPtr->jitNoThrow || !mDivPtr->jitOnlyRtThrow)
      return fprintf(stderr, "FAIL GapTryOptTest: unexpected noThrow/onlyRtThrow flags\n"), 1;
    if (!runInterpAndJit(rt, tc, "runTryIo", "()I", 100))
      return 1;
    if (!runInterpAndJit(rt, tc, "runTryCatchAll", "()I", 100))
      return 1;
    gHeap.freeAll();
  }

  // 6. Lazy builtin loading + inline SB.append(String/int)/toString, String.indexOf/substring,
  //    HashMap.getOrDefault/probe-0 put, HashSet.add/contains/size/isEmpty, coalesced const-idx BCE,
  //    and direct Math/StrictMath (sin/cos/pow/rint/fma) inside try.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    // 6a. Verify lazy builtin classes are NOT loaded eagerly at startup, then load transparently on demand.
    if (rt.loadedGroups != 0 || rt.clsInstant != nullptr || rt.clsBigDecimal != nullptr ||
        rt.clsMessageDigest != nullptr || rt.clsHttpClient != nullptr || rt.clsLogger != nullptr ||
        rt.classes.size() >= 90)
      return fprintf(stderr, "FAIL LazyBuiltinTest: eager load count=%zu groups=0x%x\n", rt.classes.size(), rt.loadedGroups), 1;
    JClass* cInst = rt.resolveClass("java/time/Instant");
    JClass* cBd = rt.resolveClass("java/math/BigDecimal");
    JClass* cMd = rt.resolveClass("java/security/MessageDigest");
    JClass* cHttp = rt.resolveClass("java/net/http/HttpClient");
    JClass* cLog = rt.resolveClass("java/util/logging/Logger");
    if (!cInst || !cBd || !cMd || !cHttp || !cLog ||
        !rt.clsDayOfWeek || !rt.clsRoundingMode || !rt.clsLevel)
      return fprintf(stderr, "FAIL LazyBuiltinTest: on-demand class resolve failed\n"), 1;
    auto hasStatObj = [&](JClass* c, const char* nm) {
      JField* f = rt.findField(c, nm);
      return f && c->statics[f->offset] != 0;
    };
    if (!hasStatObj(cInst, "EPOCH") || !hasStatObj(rt.clsDayOfWeek, "MONDAY") ||
        !hasStatObj(cBd, "ZERO") || !hasStatObj(rt.clsRoundingMode, "HALF_UP") ||
        !hasStatObj(rt.clsLevel, "INFO"))
      return fprintf(stderr, "FAIL LazyBuiltinTest: lazy static field init failed\n"), 1;

    // 6b. Bytecode test for inline SB/String/HashMap/HashSet, coalesced const-idx BCE, and Math/StrictMath.
    ClassWriter cw("GapRound2Test", "java/lang/Object");
    uint16_t cSb = cw.addClass("java/lang/StringBuilder"), cHm = cw.addClass("java/util/HashMap");
    uint16_t cHs = cw.addClass("java/util/HashSet"), cExc = cw.addClass("java/lang/Exception");
    uint16_t mSbInit = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "<init>", "()V");
    uint16_t mSbSetLen = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "setLength", "(I)V");
    uint16_t mSbAppS = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(Ljava/lang/String;)Ljava/lang/StringBuilder;");
    uint16_t mSbAppI = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(I)Ljava/lang/StringBuilder;");
    uint16_t mSbToStr = cw.addMember(CP_Methodref, "java/lang/StringBuilder", "toString", "()Ljava/lang/String;");
    uint16_t mStrIdx = cw.addMember(CP_Methodref, "java/lang/String", "indexOf", "(I)I");
    uint16_t mStrSub = cw.addMember(CP_Methodref, "java/lang/String", "substring", "(II)Ljava/lang/String;");
    uint16_t mStrLen = cw.addMember(CP_Methodref, "java/lang/String", "length", "()I");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t mHmGetDef = cw.addMember(CP_Methodref, "java/util/HashMap", "getOrDefault", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmPut = cw.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmSize = cw.addMember(CP_Methodref, "java/util/HashMap", "size", "()I");
    uint16_t mHsInit = cw.addMember(CP_Methodref, "java/util/HashSet", "<init>", "()V");
    uint16_t mHsAdd = cw.addMember(CP_Methodref, "java/util/HashSet", "add", "(Ljava/lang/Object;)Z");
    uint16_t mHsCont = cw.addMember(CP_Methodref, "java/util/HashSet", "contains", "(Ljava/lang/Object;)Z");
    uint16_t mHsSize = cw.addMember(CP_Methodref, "java/util/HashSet", "size", "()I");
    uint16_t mHsEmp = cw.addMember(CP_Methodref, "java/util/HashSet", "isEmpty", "()Z");
    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mSin = cw.addMember(CP_Methodref, "java/lang/Math", "sin", "(D)D");
    uint16_t mCos = cw.addMember(CP_Methodref, "java/lang/Math", "cos", "(D)D");
    uint16_t mPow = cw.addMember(CP_Methodref, "java/lang/Math", "pow", "(DD)D");
    uint16_t mRint = cw.addMember(CP_Methodref, "java/lang/StrictMath", "rint", "(D)D");
    uint16_t mFma = cw.addMember(CP_Methodref, "java/lang/Math", "fma", "(DDD)D");
    uint16_t sPrefix = cw.addString("k_");
    uint16_t dTwo = cw.addDouble(2.0), dHalf = cw.addDouble(2.5), dThree = cw.addDouble(3.0), dFour = cw.addDouble(4.0);

    {  // testCollInline(): loop 40 times over 8 fresh keys ("k_0".."k_7") -> SB, indexOf, substring, Map, Set.
      // loc0=sb, loc1=map, loc2=set, loc3=sum, loc4=i, loc5=key
      ByteBuf c;
      c.op2(0xbb, cSb);
      c.put({0x59});
      c.op2(0xb7, mSbInit);
      c.put({0x4b});
      c.op2(0xbb, cHm);
      c.put({0x59});
      c.op2(0xb7, mHmInit);
      c.put({0x4c});
      c.op2(0xbb, cHs);
      c.put({0x59});
      c.op2(0xb7, mHsInit);
      c.put({0x4d});
      c.put({0x2c});
      c.op2(0xb6, mHsEmp);
      c.put({0x3e});           // loc3 = set.isEmpty() ? 1 : 0 (= 1)
      c.put({0x03, 0x36, 4});  // i = 0
      size_t lp = c.b.size();
      c.put({0x15, 4, 0x10, 40});
      size_t brEnd = c.br(0xa2);
      // sb.setLength(0); sb.append("k_").append(i & 7); key = sb.toString();
      c.put({0x2a, 0x03});
      c.op2(0xb6, mSbSetLen);
      c.put({0x2a});
      c.op2(0x13, sPrefix);
      c.op2(0xb6, mSbAppS);
      c.put({0x15, 4, 0x10, 7, 0x7e});
      c.op2(0xb6, mSbAppI);
      c.op2(0xb6, mSbToStr);
      c.put({0x3a, 5});
      // sum += key.indexOf('_') (=1) + key.substring(0, 2).length() (=2)
      c.put({0x1d, 0x19, 5, 0x10, '_'});
      c.op2(0xb6, mStrIdx);
      c.put({0x60, 0x19, 5, 0x03, 0x05});
      c.op2(0xb6, mStrSub);
      c.op2(0xb6, mStrLen);
      c.put({0x60, 0x3e});
      // prev = map.getOrDefault(key, 0); map.put(key, prev + 1); sum += prev
      c.put({0x2b, 0x19, 5, 0x03});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmGetDef);
      c.op2(0xb6, mIntUnbox);
      c.put({0x59, 0x1d, 0x60, 0x3e});  // sum += prev
      c.put({0x04, 0x60});              // prev + 1
      c.op2(0xb8, mIntVal);
      c.put({0x3a, 6, 0x2b, 0x19, 5, 0x19, 6});
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      // set.add(i & 7) + set.contains(i & 7)
      c.put({0x1d, 0x2c, 0x15, 4, 0x10, 7, 0x7e});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHsAdd);
      c.put({0x60, 0x2c, 0x15, 4, 0x10, 7, 0x7e});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHsCont);
      c.put({0x60, 0x3e});
      c.put({0x84, 4, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      // return sum + map.size() + set.size() + set.isEmpty()
      // Expected: 1 + 40*(1+2) + 8*(0+1+2+3+4) + (8 + 40) + 8 + 8 + 0 = 1 + 120 + 80 + 48 + 16 = 265
      c.put({0x1d, 0x2b});
      c.op2(0xb6, mHmSize);
      c.put({0x60, 0x2c});
      c.op2(0xb6, mHsSize);
      c.put({0x60, 0x2c});
      c.op2(0xb6, mHsEmp);
      c.put({0x60, 0xac});
      cw.addMethod(0x0009, "testCollInline", "()I", 8, 7, std::move(c.b));
    }
    {  // testVecMath([D)I: coalesced const-idx v[0], v[1], v[2] + const-len new int[3] + Math/StrictMath in try.
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      uint16_t t0 = (uint16_t)c.b.size();
      // double s = Math.sin(v[0]) + Math.cos(v[1]) + Math.pow(v[2], 2.0) + StrictMath.rint(2.5) + Math.fma(2.0, 3.0, 4.0)
      c.put({0x2a, 0x03, 0x31});
      c.op2(0xb8, mSin);
      c.put({0x2a, 0x04, 0x31});
      c.op2(0xb8, mCos);
      c.put({0x63, 0x2a, 0x05, 0x31});
      c.op2(0x14, dTwo);
      c.op2(0xb8, mPow);
      c.put({0x63});
      c.op2(0x14, dHalf);
      c.op2(0xb8, mRint);
      c.put({0x63});
      c.op2(0x14, dTwo);
      c.op2(0x14, dThree);
      c.op2(0x14, dFour);
      c.op2(0xb8, mFma);
      c.put({0x63, 0x8e});  // d2i
      // int[] a = new int[3]; a[0]=10; a[1]=20; a[2]=30; return (int)s + a[0] + a[1] + a[2]
      c.put({0x06, 0xbc, 10, 0x4c, 0x2b, 0x03, 0x10, 10, 0x4f, 0x2b, 0x04, 0x10, 20, 0x4f, 0x2b, 0x05, 0x10, 30, 0x4f});
      c.put({0x2b, 0x03, 0x2e, 0x60, 0x2b, 0x04, 0x2e, 0x60, 0x2b, 0x05, 0x2e, 0x60, 0xac});
      uint16_t e0 = (uint16_t)c.b.size();
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x02, 0xac});
      ex.push_back({t0, e0, h0, cExc});
      cw.addMethod(0x0009, "testVecMath", "([D)I", 8, 2, std::move(c.b), std::move(ex));
    }
    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapRound2Test load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("GapRound2Test");
    if (!runInterpAndJit(rt, tc, "testCollInline", "()I", 265))
      return 1;
    void* vecArr = jvmNewArray(7, 3);
    double* vp = (double*)((JHeader*)vecArr + 1);
    vp[0] = 0.0;
    vp[1] = 0.0;
    vp[2] = 3.0;
    // sin(0)=0 + cos(0)=1 + pow(3,2)=9 + rint(2.5)=2 + fma(2,3,4)=10 = 22; + 60 = 82
    JMethod* mVm = rt.findMethod(tc, "testVecMath", "([D)I");
    if (!mVm || !mVm->jitFn)
      return fprintf(stderr, "FAIL GapRound2Test.testVecMath not JITted\n"), 1;
    bool sv = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *tc, *mVm, {JVal::ofRef(vecArr)}).i();
    rt.jitEnabled = sv;
    int32_t jv = (int32_t)((intptr_t (*)(void*))mVm->jitFn)(vecArr);
    if (iv != 82 || jv != 82)
      return fprintf(stderr, "FAIL GapRound2Test.testVecMath: interp=%d jit=%d expected=82\n", iv, jv), 1;
    gHeap.freeAll();
  }

  // 7. Round 3 optimizations: capturing lambda devirt/inlining, HashMap get->put reuse + probe-0 insert +
  //    inline Integer key-eq + radix Arrays.sort(int[]), and ByteBuffer unaligned 32/64-bit BE/LE fast paths.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("GapRound3Test", "java/lang/Object");
    uint16_t mLmf = cw.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                 "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;"
                                 "Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)"
                                 "Ljava/lang/invoke/CallSite;");
    uint16_t mhLmf = cw.addMethodHandle(6, mLmf);
    uint16_t mhLamA = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "GapRound3Test", "lamScaleAdd", "(III)I"));
    uint16_t mhLamB = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "GapRound3Test", "lamArrAccum", "([II)I"));
    uint16_t mtSam = cw.addMethodType("(I)I");
    uint16_t bsmA = cw.addBootstrapMethod(mhLmf, {mtSam, mhLamA, mtSam});
    uint16_t bsmB = cw.addBootstrapMethod(mhLmf, {mtSam, mhLamB, mtSam});
    uint16_t idLamA = cw.addInvokeDynamic(bsmA, "applyAsInt", "(II)Ljava/util/function/IntUnaryOperator;");
    uint16_t idLamB = cw.addInvokeDynamic(bsmB, "applyAsInt", "([I)Ljava/util/function/IntUnaryOperator;");
    uint16_t mApply = cw.addMember(CP_InterfaceMethodref, "java/util/function/IntUnaryOperator", "applyAsInt", "(I)I");

    uint16_t cHm = cw.addClass("java/util/HashMap"), cHs = cw.addClass("java/util/HashSet");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "(I)V");
    uint16_t mHmGetDef = cw.addMember(CP_Methodref, "java/util/HashMap", "getOrDefault", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmPut = cw.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmSize = cw.addMember(CP_Methodref, "java/util/HashMap", "size", "()I");
    uint16_t mHsInit = cw.addMember(CP_Methodref, "java/util/HashSet", "<init>", "()V");
    uint16_t mHsAdd = cw.addMember(CP_Methodref, "java/util/HashSet", "add", "(Ljava/lang/Object;)Z");
    uint16_t mHsSize = cw.addMember(CP_Methodref, "java/util/HashSet", "size", "()I");
    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mSortI = cw.addMember(CP_Methodref, "java/util/Arrays", "sort", "([I)V");

    uint16_t mBbAlloc = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "allocate", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbOrder = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "order", "(Ljava/nio/ByteOrder;)Ljava/nio/ByteBuffer;");
    uint16_t fBoLe = cw.addMember(CP_Fieldref, "java/nio/ByteOrder", "LITTLE_ENDIAN", "Ljava/nio/ByteOrder;");
    uint16_t fBoBe = cw.addMember(CP_Fieldref, "java/nio/ByteOrder", "BIG_ENDIAN", "Ljava/nio/ByteOrder;");
    uint16_t mBbPutI = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putInt", "(I)Ljava/nio/ByteBuffer;");
    uint16_t mBbPutIAt = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putInt", "(II)Ljava/nio/ByteBuffer;");
    uint16_t mBbGetI = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getInt", "()I");
    uint16_t mBbGetIAt = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getInt", "(I)I");
    uint16_t mBbPutL = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putLong", "(J)Ljava/nio/ByteBuffer;");
    uint16_t mBbGetL = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getLong", "()J");
    uint16_t mBbPutD = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "putDouble", "(ID)Ljava/nio/ByteBuffer;");
    uint16_t mBbGetD = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "getDouble", "(I)D");
    uint16_t mBbFlip = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "flip", "()Ljava/nio/ByteBuffer;");
    uint16_t mBbPos = cw.addMember(CP_Methodref, "java/nio/ByteBuffer", "position", "(I)Ljava/nio/ByteBuffer;");
    uint16_t cUflow = cw.addClass("java/nio/BufferUnderflowException");
    uint16_t cHexInt = cw.addInt(0x12345678);
    uint16_t cBigLong = cw.addLong(0x0102030405060708LL);
    uint16_t cDblVal = cw.addDouble(42.25);

    {  // static int lamScaleAdd(int scale, int bias, int x) { return x * scale + bias; }
      ByteBuf c;
      c.put({0x1c, 0x1a, 0x68, 0x1b, 0x60, 0xac});
      cw.addMethod(0x0009, "lamScaleAdd", "(III)I", 4, 3, std::move(c.b));
    }
    {  // static int lamArrAccum(int[] st, int x) { st[0] += x; return st[0]; }
      ByteBuf c;
      c.put({0x2a, 0x03, 0x2a, 0x03, 0x2e, 0x1b, 0x60, 0x4f, 0x2a, 0x03, 0x2e, 0xac});
      cw.addMethod(0x0009, "lamArrAccum", "([II)I", 5, 2, std::move(c.b));
    }
    {  // testLambdaAndMap(): exercises two distinct capturing lambdas on IntUnaryOperator,
       // HashMap getOrDefault->put reuse + probe-0 empty insert, HashSet.add with boxed Integer > 127, and radix sort (n=300).
      // loc0=fA, loc1=fB, loc2=map, loc3=set, loc4=i, loc5=sum, loc6=key
      ByteBuf c;
      c.put({0x06, 0x08});  // scale=3, bias=5
      c.op2(0xba, idLamA);
      c.put({0x00, 0x00, 0x4b});
      c.put({0x04, 0xbc, 10});  // new int[1]
      c.op2(0xba, idLamB);
      c.put({0x00, 0x00, 0x4c});
      c.op2(0xbb, cHm);
      c.put({0x59, 0x10, 64});
      c.op2(0xb7, mHmInit);
      c.put({0x4d});
      c.op2(0xbb, cHs);
      c.put({0x59});
      c.op2(0xb7, mHsInit);
      c.put({0x4e});
      c.put({0x03, 0x36, 4, 0x03, 0x36, 5});  // i=0, sum=0
      size_t lp = c.b.size();
      c.put({0x15, 4, 0x10, 40});
      size_t brEnd = c.br(0xa2);
      // key = Integer.valueOf(200 + (i & 15)) (outside -128..127 cache!)
      c.put({0x11, 0, 200, 0x15, 4, 0x10, 15, 0x7e, 0x60});
      c.op2(0xb8, mIntVal);
      c.put({0x3a, 6});
      // int prev = map.getOrDefault(key, 0); map.put(key, fA.applyAsInt(prev) + 1);
      c.put({0x2c, 0x19, 6, 0x03});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmGetDef);
      c.op2(0xb6, mIntUnbox);
      c.put({0x2a, 0x5f});  // fA, prev
      c.op2(0xb9, mApply);
      c.put({0x02, 0x00, 0x04, 0x60});
      c.op2(0xb8, mIntVal);
      c.put({0x2c, 0x5f, 0x19, 6, 0x5f});
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      // sum += fB.applyAsInt(set.add(key) ? 10 : 1);
      c.put({0x2d, 0x19, 6});
      c.op2(0xb6, mHsAdd);
      size_t brDup = c.br(0x99);
      c.put({0x10, 10});
      size_t brJ = c.br(0xa7);
      c.patchBr(brDup, c.b.size());
      c.put({0x04});
      c.patchBr(brJ, c.b.size());
      c.put({0x2b, 0x5f});
      c.op2(0xb9, mApply);
      c.put({0x02, 0x00, 0x15, 5, 0x60, 0x36, 5});
      c.put({0x84, 4, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      // Radix sort check on 300 ints including negatives, INT_MIN, INT_MAX:
      // arr[k] = (k == 0) ? INT_MIN : (k == 1) ? INT_MAX : ((k * 37) % 500) - 250
      c.put({0x11, 1, 44, 0xbc, 10, 0x3a, 6});  // int[300] in loc6
      c.put({0x03, 0x36, 4});
      size_t lp2 = c.b.size();
      c.put({0x15, 4, 0x11, 1, 44});
      size_t brEnd2 = c.br(0xa2);
      c.put({0x19, 6, 0x15, 4, 0x15, 4, 0x10, 37, 0x68, 0x11, 1, 244, 0x70, 0x11, 0, 250, 0x64, 0x4f});
      c.put({0x84, 4, 1});
      c.patchBr(c.br(0xa7), lp2);
      c.patchBr(brEnd2, c.b.size());
      c.put({0x19, 6, 0x03});
      c.op2(0x13, cw.addInt(INT32_MIN));
      c.put({0x4f, 0x19, 6, 0x04});
      c.op2(0x13, cw.addInt(INT32_MAX));
      c.put({0x4f, 0x19, 6});
      c.op2(0xb8, mSortI);
      // Verify arr[0]==INT_MIN, arr[299]==INT_MAX, and arr[1] <= arr[150] <= arr[298] -> add 1000
      c.put({0x19, 6, 0x03, 0x2e});
      c.op2(0x13, cw.addInt(INT32_MIN));
      size_t brBad1 = c.br(0xa0);
      c.put({0x19, 6, 0x11, 1, 43, 0x2e});
      c.op2(0x13, cw.addInt(INT32_MAX));
      size_t brBad2 = c.br(0xa0);
      c.put({0x19, 6, 0x04, 0x2e, 0x19, 6, 0x11, 0, 150, 0x2e});
      size_t brBad3 = c.br(0xa3);
      c.put({0x19, 6, 0x11, 0, 150, 0x2e, 0x19, 6, 0x11, 1, 42, 0x2e});
      size_t brBad4 = c.br(0xa3);
      c.put({0x15, 5, 0x11, 3, 232, 0x60, 0x36, 5});  // sum += 1000
      c.patchBr(brBad1, c.b.size());
      c.patchBr(brBad2, c.b.size());
      c.patchBr(brBad3, c.b.size());
      c.patchBr(brBad4, c.b.size());
      // Return sum + map.size() + set.size() + map.getOrDefault(200, 0).intValue()
      c.put({0x15, 5, 0x2c});
      c.op2(0xb6, mHmSize);
      c.put({0x60, 0x2d});
      c.op2(0xb6, mHsSize);
      c.put({0x60, 0x2c, 0x11, 0, 200});
      c.op2(0xb8, mIntVal);
      c.put({0x03});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmGetDef);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0xac});
      cw.addMethod(0x0009, "testLambdaAndMap", "()I", 8, 7, std::move(c.b));
    }
    {  // testByteBufferFast(): BE & LE relative + unaligned indexed getInt/putInt/getLong/putLong/getDouble/putDouble + underflow check.
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      // ByteBuffer bb = ByteBuffer.allocate(32); (default BIG_ENDIAN)
      c.put({0x10, 32});
      c.op2(0xb8, mBbAlloc);
      c.put({0x4b});
      // bb.putInt(0x12345678).putLong(0x0102030405060708L); bb.putDouble(13, 42.25); bb.flip();
      c.put({0x2a});
      c.op2(0x13, cHexInt);
      c.op2(0xb6, mBbPutI);
      c.op2(0x14, cBigLong);
      c.op2(0xb6, mBbPutL);
      c.put({0x57, 0x2a, 0x10, 13});
      c.op2(0x14, cDblVal);
      c.op2(0xb6, mBbPutD);
      c.put({0x57, 0x2a, 0x10, 21});
      c.op2(0xb6, mBbPos);
      c.op2(0xb6, mBbFlip);
      c.put({0x57});
      // int a = bb.getInt(); long b = bb.getLong(); int d = (int)bb.getDouble(13);
      c.put({0x2a});
      c.op2(0xb6, mBbGetI);
      c.put({0x3c, 0x2a});
      c.op2(0xb6, mBbGetL);
      c.put({0x41, 0x2a, 0x10, 13});
      c.op2(0xb6, mBbGetD);
      c.put({0x8e, 0x36, 4});
      // Switch to LITTLE_ENDIAN, write unaligned at index 1, read back via getInt(1) and BE getInt(1) byte-swap!
      c.put({0x2a});
      c.op2(0xb2, fBoLe);
      c.op2(0xb6, mBbOrder);
      c.put({0x04});
      c.op2(0x13, cHexInt);
      c.op2(0xb6, mBbPutIAt);
      c.put({0x57, 0x2a, 0x04});
      c.op2(0xb6, mBbGetIAt);
      c.put({0x36, 5});  // loc5 = 0x12345678
      c.put({0x2a});
      c.op2(0xb2, fBoBe);
      c.op2(0xb6, mBbOrder);
      c.put({0x04});
      c.op2(0xb6, mBbGetIAt);
      c.put({0x36, 6});  // loc6 = 0x78563412 (bswapped!)
      // Trigger BufferUnderflowException on bb.position(20).getInt() inside try/catch -> +7
      c.put({0x03, 0x36, 7});
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x2a, 0x10, 20});
      c.op2(0xb6, mBbPos);
      c.op2(0xb6, mBbGetI);
      c.put({0x57});
      uint16_t e0 = (uint16_t)c.b.size();
      size_t brOk = c.br(0xa7);
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x10, 7, 0x36, 7});
      c.patchBr(brOk, c.b.size());
      ex.push_back({t0, e0, h0, cUflow});
      // Combine: (a == 0x12345678 ? 100 : 0) + (b == 0x0102030405060708L ? 200 : 0) + d(=42)
      //        + (loc5 == 0x12345678 ? 300 : 0) + (loc6 == 0x78563412 ? 400 : 0) + loc7(=7) = 1049
      c.put({0x15, 4, 0x15, 7, 0x60});
      c.put({0x1b});
      c.op2(0x13, cHexInt);
      size_t b1 = c.br(0xa0);
      c.put({0x10, 100, 0x60});
      c.patchBr(b1, c.b.size());
      c.put({0x20});
      c.op2(0x14, cBigLong);
      c.put({0x94});
      size_t b2 = c.br(0x9a);
      c.put({0x11, 0, 200, 0x60});
      c.patchBr(b2, c.b.size());
      c.put({0x15, 5});
      c.op2(0x13, cHexInt);
      size_t b3 = c.br(0xa0);
      c.put({0x11, 1, 44, 0x60});
      c.patchBr(b3, c.b.size());
      c.put({0x15, 6});
      c.op2(0x13, cw.addInt(0x78563412));
      size_t b4 = c.br(0xa0);
      c.put({0x11, 1, 144, 0x60});
      c.patchBr(b4, c.b.size());
      c.put({0xac});
      cw.addMethod(0x0009, "testByteBufferFast", "()I", 8, 8, std::move(c.b), std::move(ex));
    }

    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL GapRound3Test load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("GapRound3Test");
    // Expected for testLambdaAndMap:
    // fB accumulates +10 for i=0..15 (16 new keys -> 10,20,...,160; sum=1360) and +1 for i=16..39 (24 dups -> 161..184; sum=4140) => 5500
    // + 1000 (radix sort) + 16 (map.size) + 16 (set.size) + key 200 value (3 hits: 0->6->24->78) = 6610
    if (!runInterpAndJit(rt, tc, "testLambdaAndMap", "()I", 6610))
      return 1;
    if (!runInterpAndJit(rt, tc, "testByteBufferFast", "()I", 1049))
      return 1;
    gHeap.freeAll();
  }

  // Test 7: Lua Round 3 JIT ports (shortSubstrCache + GC invalidation, inline String.equals / HashMap<String,V> probe-0 + collisions,
  //         2-way counted-loop unswitching, 4-byte LE/BE byte[] fusion + OOB, non-escaping small-object scalarization, ref-free GC mark skip).
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);

    // 7a. Interface OpIface + 2 concrete implementations (OpAdd3, OpMul2) for counted-loop unswitching.
    {
      ClassWriter cw("OpIface", "java/lang/Object", 0x0601);
      cw.addMethod(0x0401, "apply", "(I)I", 0, 0, {});
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL OpIface load\n"), 1;
    }
    auto makeOpImpl = [&](const char* name, uint8_t arithOp, uint8_t kOp) {
      ClassWriter cw(name, "java/lang/Object", 0x0021);
      cw.ifaces.push_back(cw.addClass("OpIface"));
      uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      ByteBuf ci;
      ci.put({0x2a});
      ci.op2(0xb7, mObjInit);
      ci.put({0xb1});
      cw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(ci.b));
      ByteBuf ca;
      ca.put({0x1b, kOp, arithOp, 0xac});  // return x <op> k;
      cw.addMethod(0x0001, "apply", "(I)I", 2, 2, std::move(ca.b));
      return cw.finish();
    };
    auto bOp1 = makeOpImpl("OpAdd3", 0x60, 0x06);  // x + 3
    auto bOp2 = makeOpImpl("OpMul2", 0x68, 0x05);  // x * 2
    if (!rt.loadBytes(bOp1.data(), bOp1.size()) || !rt.loadBytes(bOp2.data(), bOp2.size()))
      return fprintf(stderr, "FAIL OpImpl load\n"), 1;

    // 7b. Ref-free small value class Val2(int x, int y) for scalarization & ref-free GC mark skip.
    {
      ClassWriter cw("Val2", "java/lang/Object", 0x0021);
      cw.addField(0x0001, "x", "I");
      cw.addField(0x0001, "y", "I");
      uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t fX = cw.addMember(CP_Fieldref, "Val2", "x", "I");
      uint16_t fY = cw.addMember(CP_Fieldref, "Val2", "y", "I");
      ByteBuf ci;
      ci.put({0x2a});
      ci.op2(0xb7, mObjInit);
      ci.put({0x2a, 0x1b});
      ci.op2(0xb5, fX);
      ci.put({0x2a, 0x1c});
      ci.op2(0xb5, fY);
      ci.put({0xb1});
      cw.addMethod(0x0001, "<init>", "(II)V", 3, 3, std::move(ci.b));
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL Val2 load\n"), 1;
    }

    // 7c. Ref-bearing binary tree node Node2(Node2 a, Node2 b, int v) for GC tail-chaining.
    {
      ClassWriter cw("Node2", "java/lang/Object", 0x0021);
      cw.addField(0x0001, "a", "LNode2;");
      cw.addField(0x0001, "b", "LNode2;");
      cw.addField(0x0001, "v", "I");
      uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
      uint16_t fA = cw.addMember(CP_Fieldref, "Node2", "a", "LNode2;");
      uint16_t fB = cw.addMember(CP_Fieldref, "Node2", "b", "LNode2;");
      uint16_t fV = cw.addMember(CP_Fieldref, "Node2", "v", "I");
      ByteBuf ci;
      ci.put({0x2a});
      ci.op2(0xb7, mObjInit);
      ci.put({0x2a, 0x2b});
      ci.op2(0xb5, fA);
      ci.put({0x2a, 0x2c});
      ci.op2(0xb5, fB);
      ci.put({0x2a, 0x1d});
      ci.op2(0xb5, fV);
      ci.put({0xb1});
      cw.addMethod(0x0001, "<init>", "(LNode2;LNode2;I)V", 3, 4, std::move(ci.b));
      auto b = cw.finish();
      if (!rt.loadBytes(b.data(), b.size()))
        return fprintf(stderr, "FAIL Node2 load\n"), 1;
    }

    // 7d. Driver class LuaR3PortTest exercising all 5 ported optimizations.
    ClassWriter cw("LuaR3PortTest");
    uint16_t cHm = cw.addClass("java/util/HashMap");
    uint16_t cHs = cw.addClass("java/util/HashSet");
    uint16_t cStr = cw.addClass("java/lang/String");
    uint16_t cVal2 = cw.addClass("Val2");
    uint16_t cNode2 = cw.addClass("Node2");
    uint16_t cOp1 = cw.addClass("OpAdd3");
    uint16_t cOp2 = cw.addClass("OpMul2");
    uint16_t cOob = cw.addClass("java/lang/ArrayIndexOutOfBoundsException");
    uint16_t mHmInit = cw.addMember(CP_Methodref, "java/util/HashMap", "<init>", "(I)V");
    uint16_t mHmPut = cw.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmGet = cw.addMember(CP_Methodref, "java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHmGetDef = cw.addMember(CP_Methodref, "java/util/HashMap", "getOrDefault", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHsInit = cw.addMember(CP_Methodref, "java/util/HashSet", "<init>", "()V");
    uint16_t mHsAdd = cw.addMember(CP_Methodref, "java/util/HashSet", "add", "(Ljava/lang/Object;)Z");
    uint16_t mHsCont = cw.addMember(CP_Methodref, "java/util/HashSet", "contains", "(Ljava/lang/Object;)Z");
    uint16_t mStrSub2 = cw.addMember(CP_Methodref, "java/lang/String", "substring", "(II)Ljava/lang/String;");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mStrHash = cw.addMember(CP_Methodref, "java/lang/String", "hashCode", "()I");
    uint16_t mStrInitS = cw.addMember(CP_Methodref, "java/lang/String", "<init>", "(Ljava/lang/String;)V");
    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mSysGc = cw.addMember(CP_Methodref, "java/lang/System", "gc", "()V");
    uint16_t mOpApply = cw.addMember(CP_InterfaceMethodref, "OpIface", "apply", "(I)I");
    uint16_t mOp1Init = cw.addMember(CP_Methodref, "OpAdd3", "<init>", "()V");
    uint16_t mOp2Init = cw.addMember(CP_Methodref, "OpMul2", "<init>", "()V");
    uint16_t mVal2Init = cw.addMember(CP_Methodref, "Val2", "<init>", "(II)V");
    uint16_t fVal2X = cw.addMember(CP_Fieldref, "Val2", "x", "I");
    uint16_t fVal2Y = cw.addMember(CP_Fieldref, "Val2", "y", "I");
    uint16_t mNode2Init = cw.addMember(CP_Methodref, "Node2", "<init>", "(LNode2;LNode2;I)V");
    uint16_t fNode2A = cw.addMember(CP_Fieldref, "Node2", "a", "LNode2;");
    uint16_t fNode2B = cw.addMember(CP_Fieldref, "Node2", "b", "LNode2;");
    uint16_t fNode2V = cw.addMember(CP_Fieldref, "Node2", "v", "I");
    uint16_t mRunLoop = cw.addMember(CP_Methodref, "LuaR3PortTest", "runOpLoop", "(LOpIface;I)I");

    uint16_t sDna = cw.addString("ACGTACGTACGTACGTGGTATTTTAATTTATAGTACGTAC");
    uint16_t sAcg = cw.addString("ACG");
    uint16_t sCol1 = cw.addString("Aa");
    uint16_t sCol2 = cw.addString("BB");
    uint16_t sMed = cw.addString("ACGTACGTACGT");         // 12 bytes
    uint16_t sLong = cw.addString("GGTATTTTAATTTATAGT");  // 18 bytes

    {  // static int runOpLoop(OpIface op, int n): counted loop with invariant polymorphic interface receiver!
      ByteBuf c;
      // loc0=op, loc1=n, loc2=sum, loc3=i
      c.put({0x03, 0x3d, 0x03, 0x3e});
      size_t lp = c.b.size();
      c.put({0x1d, 0x1b});
      size_t brEnd = c.br(0xa2);
      c.put({0x1c, 0x2a, 0x1d});
      c.op2(0xb9, mOpApply);
      c.put({0x02, 0x00, 0x60, 0x3d, 0x84, 3, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      c.put({0x1c, 0xac});
      cw.addMethod(0x0009, "runOpLoop", "(LOpIface;I)I", 4, 4, std::move(c.b));
    }
    {  // static int testUnswitch(): runOpLoop(new OpAdd3(), 50) + runOpLoop(new OpMul2(), 50)
      // OpAdd3: sum_{0..49}(i+3) = 1225 + 150 = 1375; OpMul2: sum_{0..49}(2i) = 2450; total = 3825
      ByteBuf c;
      c.op2(0xbb, cOp1);
      c.put({0x59});
      c.op2(0xb7, mOp1Init);
      c.put({0x10, 50});
      c.op2(0xb8, mRunLoop);
      c.op2(0xbb, cOp2);
      c.put({0x59});
      c.op2(0xb7, mOp2Init);
      c.put({0x10, 50});
      c.op2(0xb8, mRunLoop);
      c.put({0x60, 0xac});
      cw.addMethod(0x0009, "testUnswitch", "()I", 4, 2, std::move(c.b));
    }
    {  // static int testSubstrAndMap(): shortSubstrCache (1..7, 8..16, 17..23, >23) across GC + new String != + HashMap<String,Int> probe-0 + Aa/BB hash collision!
      // loc0=dna, loc1=map, loc2=set, loc3=i, loc4=acc, loc5=sub
      ByteBuf c;
      c.op2(0x13, sDna);
      c.put({0x4b});
      c.op2(0xbb, cHm);
      c.put({0x59, 0x10, 32});
      c.op2(0xb7, mHmInit);
      c.put({0x4c});
      c.op2(0xbb, cHs);
      c.put({0x59});
      c.op2(0xb7, mHsInit);
      c.put({0x4d});
      c.put({0x03, 0x36, 4});  // acc = 0
      // Loop 2 rounds (round 0 before GC, round 1 after System.gc())!
      c.put({0x03, 0x36, 3});
      size_t lp = c.b.size();
      c.put({0x15, 3, 0x05});
      size_t brEnd = c.br(0xa2);
      // sub = dna.substring(0, 3) ("ACG"); if (sub.equals("ACG")) acc += 10;
      c.put({0x2a, 0x03, 0x06});
      c.op2(0xb6, mStrSub2);
      c.put({0x3a, 5, 0x19, 5});
      c.op2(0x13, sAcg);
      c.op2(0xb6, mStrEq);
      size_t b1 = c.br(0x99);
      c.put({0x84, 4, 10});
      c.patchBr(b1, c.b.size());
      // sub2 = dna.substring(4, 7) ("ACG"): cached identical & equal, put/get in map + set
      c.put({0x2a, 0x07, 0x10, 7});
      c.op2(0xb6, mStrSub2);
      c.put({0x3a, 5});
      // int prev = map.getOrDefault(sub, 0); map.put(sub, prev + 1);
      c.put({0x2b, 0x19, 5, 0x03});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmGetDef);
      c.op2(0xb6, mIntUnbox);
      c.put({0x04, 0x60});
      c.op2(0xb8, mIntVal);
      c.put({0x2b, 0x5f, 0x19, 5, 0x5f});
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      // Medium 12-byte substring dna.substring(0, 12) + 18-byte dna.substring(16, 34) in map & equals!
      c.put({0x2a, 0x03, 0x10, 12});
      c.op2(0xb6, mStrSub2);
      c.put({0x3a, 5, 0x19, 5});
      c.op2(0x13, sMed);
      c.op2(0xb6, mStrEq);
      size_t b2 = c.br(0x99);
      c.put({0x84, 4, 20});
      c.patchBr(b2, c.b.size());
      c.put({0x2c, 0x19, 5});
      c.op2(0xb6, mHsAdd);
      c.put({0x57});
      c.put({0x2a, 0x10, 16, 0x10, 34});
      c.op2(0xb6, mStrSub2);
      c.put({0x3a, 5, 0x19, 5});
      c.op2(0x13, sLong);
      c.op2(0xb6, mStrEq);
      size_t b3 = c.br(0x99);
      c.put({0x84, 4, 30});
      c.patchBr(b3, c.b.size());
      c.put({0x2b, 0x19, 5, 0x10, 7});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      // Force GC between rounds to verify shortSubCache sweep invalidation!
      c.op2(0xb8, mSysGc);
      c.put({0x84, 3, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      // HashMap String hash collision test: "Aa" and "BB" both have hashCode() == 2112!
      c.put({0x2b});
      c.op2(0x13, sCol1);
      c.put({0x10, 11});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57, 0x2b});
      c.op2(0x13, sCol2);
      c.put({0x10, 22});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHmPut);
      c.put({0x57});
      // Verify map.get("Aa") == 11, map.get("BB") == 22, map.get("ACG") == 2, set.contains(sMed) == true, new String("ACG") != "ACG"
      c.put({0x15, 4, 0x2b});
      c.op2(0x13, sCol1);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2b});
      c.op2(0x13, sCol2);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2b});
      c.op2(0x13, sAcg);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2b});
      c.op2(0x13, sLong);
      c.op2(0xb6, mHmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2c});
      c.op2(0x13, sMed);
      c.op2(0xb6, mHsCont);
      c.put({0x60});
      // new String("ACG") != "ACG" && new String("ACG").equals("ACG") -> +100
      c.op2(0xbb, cStr);
      c.put({0x59});
      c.op2(0x13, sAcg);
      c.op2(0xb7, mStrInitS);
      c.put({0x3a, 5, 0x19, 5});
      c.op2(0x13, sAcg);
      size_t bSame = c.br(0xa5);  // if_acmpeq -> skip +100
      c.put({0x19, 5});
      c.op2(0x13, sAcg);
      c.op2(0xb6, mStrEq);
      size_t bNeq = c.br(0x99);
      c.put({0x10, 100, 0x60});
      c.patchBr(bSame, c.b.size());
      c.patchBr(bNeq, c.b.size());
      // Verify hashCode of cached short substring matches sAcg.hashCode() -> +50
      c.put({0x2a, 0x03, 0x06});
      c.op2(0xb6, mStrSub2);
      c.op2(0xb6, mStrHash);
      c.op2(0x13, sAcg);
      c.op2(0xb6, mStrHash);
      size_t bHne = c.br(0xa0);
      c.put({0x10, 50, 0x60});
      c.patchBr(bHne, c.b.size());
      c.put({0xac});
      // Expected: acc = 2*(10+20+30)=120 + 11 + 22 + 2 + 7 + 1 + 100 + 50 = 313
      cw.addMethod(0x0009, "testSubstrAndMap", "()I", 6, 6, std::move(c.b));
    }
    {  // static int testByte4Fusion(): tests 4-byte LE, 4-byte BE, omitted-mask MSB, and coalesced OOB throw!
      // loc0=byte[] b, loc1=i, loc2=acc, loc3=oobHit
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      // byte[] b = { 0x01, (byte)0x80, (byte)0xfe, (byte)0x7f, (byte)0xaa, 0x55, 0x00, (byte)0xff }
      c.put({0x10, 8, 0xbc, 8, 0x4b});
      static constexpr int8_t kInitB[8] = {0x01, (int8_t)0x80, (int8_t)0xfe, 0x7f, (int8_t)0xaa, 0x55, 0x00, (int8_t)0xff};
      for (int k = 0; k < 8; k++)
        c.put({0x2a, (uint8_t)(0x10), (uint8_t)k, 0x10, (uint8_t)kInitB[k], 0x54});
      // Loop i = 0, 4: accumulate LE + BE + no-mask-MSB LE
      c.put({0x03, 0x3d, 0x03, 0x3c});  // acc=0, i=0
      size_t lp = c.b.size();
      c.put({0x1b, 0x10, 8});
      size_t brEnd = c.br(0xa2);
      // 1) LE: (b[i] & 0xff) | ((b[i+1] & 0xff) << 8) | ((b[i+2] & 0xff) << 16) | ((b[i+3] & 0xff) << 24)
      c.put({0x2a, 0x1b, 0x33, 0x11, 0, 255, 0x7e});
      c.put({0x2a, 0x1b, 0x04, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 8, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x05, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 16, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x06, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 24, 0x78, 0x80});
      // 2) BE: ((b[i] & 0xff) << 24) | ((b[i+1] & 0xff) << 16) | ((b[i+2] & 0xff) << 8) | (b[i+3] & 0xff)
      c.put({0x2a, 0x1b, 0x33, 0x11, 0, 255, 0x7e, 0x10, 24, 0x78});
      c.put({0x2a, 0x1b, 0x04, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 16, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x05, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 8, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x06, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x80});
      c.put({0x82});  // xor LE ^ BE
      // 3) Unmasked MSB LE: (b[i+3] << 24) | ((b[i+2] & 0xff) << 16) | ((b[i+1] & 0xff) << 8) | (b[i] & 0xff)
      c.put({0x2a, 0x1b, 0x06, 0x60, 0x33, 0x10, 24, 0x78});
      c.put({0x2a, 0x1b, 0x05, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 16, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x04, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 8, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x33, 0x11, 0, 255, 0x7e, 0x80});
      c.put({0x60, 0x1c, 0x60, 0x3d});  // acc += (LE ^ BE) + LE2
      c.put({0x84, 1, 4});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      // Coalesced OOB check at i = 6 (b.length == 8, i+3 == 9 >= 8 -> must throw ArrayIndexOutOfBoundsException!)
      c.put({0x03, 0x3e, 0x10, 6, 0x3c});
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x2a, 0x1b, 0x33, 0x11, 0, 255, 0x7e});
      c.put({0x2a, 0x1b, 0x04, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 8, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x05, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 16, 0x78, 0x80});
      c.put({0x2a, 0x1b, 0x06, 0x60, 0x33, 0x11, 0, 255, 0x7e, 0x10, 24, 0x78, 0x80});
      c.put({0x57});
      uint16_t e0 = (uint16_t)c.b.size();
      size_t brOk = c.br(0xa7);
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x10, 77, 0x3e});
      c.patchBr(brOk, c.b.size());
      ex.push_back({t0, e0, h0, cOob});
      c.put({0x1c, 0x1d, 0x60, 0xac});
      cw.addMethod(0x0009, "testByte4Fusion", "()I", 6, 4, std::move(c.b), std::move(ex));
    }
    {  // static int testScalarAndRefFreeGc(): non-escaping Val2 scalarization loop + Node2/Val2/int[] GC stress!
      // loc0=sum, loc1=i, loc2=v (scalarized!), loc3=root, loc4=arr
      ByteBuf c;
      c.put({0x03, 0x3b, 0x03, 0x3c});
      size_t lp = c.b.size();
      c.put({0x1b, 0x10, 100});
      size_t brEnd = c.br(0xa2);
      c.op2(0xbb, cVal2);
      c.put({0x59, 0x1b, 0x1b, 0x06, 0x68});
      c.op2(0xb7, mVal2Init);
      c.put({0x4d, 0x1a, 0x2c});
      c.op2(0xb4, fVal2X);
      c.put({0x2c});
      c.op2(0xb4, fVal2Y);
      c.put({0x60, 0x60, 0x3b, 0x84, 1, 1});
      c.patchBr(c.br(0xa7), lp);
      c.patchBr(brEnd, c.b.size());
      // Build a small Node2 tree + int[16] + live Val2, run System.gc(), read fields back!
      c.put({0x10, 16, 0xbc, 10, 0x3a, 4, 0x19, 4, 0x05, 0x10, 42, 0x4f});  // arr[2] = 42
      c.op2(0xbb, cNode2);
      c.put({0x59});
      c.op2(0xbb, cNode2);
      c.put({0x59, 0x01, 0x01, 0x10, 7});
      c.op2(0xb7, mNode2Init);
      c.op2(0xbb, cNode2);
      c.put({0x59, 0x01, 0x01, 0x10, 9});
      c.op2(0xb7, mNode2Init);
      c.put({0x10, 11});
      c.op2(0xb7, mNode2Init);
      c.put({0x4e});
      c.op2(0xb8, mSysGc);
      // sum = sum_{0..99}(4*i) = 19800 + root.v(11) + root.a.v(7) + root.b.v(9) + arr[2](42) = 19869
      c.put({0x1a, 0x2d});
      c.op2(0xb4, fNode2V);
      c.put({0x60, 0x2d});
      c.op2(0xb4, fNode2A);
      c.op2(0xb4, fNode2V);
      c.put({0x60, 0x2d});
      c.op2(0xb4, fNode2B);
      c.op2(0xb4, fNode2V);
      c.put({0x60, 0x19, 4, 0x05, 0x2e, 0x60, 0xac});
      cw.addMethod(0x0009, "testScalarAndRefFreeGc", "()I", 8, 5, std::move(c.b));
    }

    auto b = cw.finish();
    if (!rt.loadBytes(b.data(), b.size()))
      return fprintf(stderr, "FAIL LuaR3PortTest load\n"), 1;
    JClass* cV2 = rt.findClass("Val2");
    JClass* cN2 = rt.findClass("Node2");
    if (!cV2 || !cN2 || cV2->hasRefFields || !cN2->hasRefFields)
      return fprintf(stderr, "FAIL hasRefFields check: Val2=%d Node2=%d\n", cV2 ? cV2->hasRefFields : -1, cN2 ? cN2->hasRefFields : -1), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    if (jit.unswitchLoopCount < 1 || jit.byte4FuseCount < 3 || jit.scalarObjCount < 1)
      return fprintf(stderr, "FAIL LuaR3PortTest opt counts: unswitch=%u byte4=%u scalar=%u\n",
                     jit.unswitchLoopCount, jit.byte4FuseCount, jit.scalarObjCount),
             1;
    JClass* tc = rt.findClass("LuaR3PortTest");
    if (!runInterpAndJit(rt, tc, "testUnswitch", "()I", 3825))
      return 1;
    if (!runInterpAndJit(rt, tc, "testSubstrAndMap", "()I", 313))
      return 1;
    {
      // Verify Byte4Fusion exact match between interpreter and JIT!
      JMethod* m = rt.findMethod(tc, "testByte4Fusion", "()I");
      if (!m || !m->jitFn)
        return fprintf(stderr, "FAIL testByte4Fusion not JITted\n"), 1;
      bool savedJit = rt.jitEnabled;
      rt.jitEnabled = false;
      int32_t iv = interpret(rt, *tc, *m, {}).i();
      rt.jitEnabled = savedJit;
      int32_t jv = (int32_t)((intptr_t (*)())m->jitFn)();
      if (iv != jv)
        return fprintf(stderr, "FAIL testByte4Fusion: interp=%d jit=%d\n", iv, jv), 1;
    }
    if (!runInterpAndJit(rt, tc, "testScalarAndRefFreeGc", "()I", 19869))
      return 1;
    gHeap.freeAll();
  }

  return 0;
}

__attribute__((noinline, cold)) static int runJvmCore4Tests(bool verifyIr, bool dumpIr) {
  auto runInterpAndJit = [&](JvmRuntime& rt, JClass* cls, const char* mn, const char* md, int32_t expected) -> bool {
    JMethod* m = rt.findMethod(cls, mn, md);
    if (!m || !m->jitFn)
      return fprintf(stderr, "FAIL %s.%s not JIT-compiled\n", cls->name.c_str(), mn), false;
    bool sv = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *cls, *m, {}).i();
    rt.jitEnabled = sv;
    int32_t jv = (int32_t)((intptr_t (*)())m->jitFn)();
    if (iv != expected || jv != expected)
      return fprintf(stderr, "FAIL %s.%s: interp=%d jit=%d expected=%d\n", cls->name.c_str(), mn, iv, jv, expected), false;
    return true;
  };
  auto emitCondInc = [](ByteBuf& c, uint8_t scoreLoc, uint8_t cmpOp, int32_t bit) {
    // cmpOp is the JUMP-IF-FAIL opcode (e.g. 0x99=ifeq, 0xa0=if_icmpne, 0x9a=ifne)
    size_t skip = c.br(cmpOp);
    c.put({0x15, scoreLoc});
    c.put({0x11, (uint8_t)(bit >> 8), (uint8_t)bit});
    c.put({0x80, 0x36, scoreLoc});  // score |= bit
    c.patchBr(skip, c.b.size());
  };

  // C4-1: TreeMap (navigable + custom Comparator), PriorityQueue (heap + remove), ArrayDeque/LinkedList/Stack/Vector/Hashtable,
  //       GC-integrated WeakHashMap, List/Set/Map.of & copyOf + Java 21 Sequenced*, Optional*, StringJoiner, Objects.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("Core4CollTest", "java/lang/Object");
    uint16_t cTm = cw.addClass("java/util/TreeMap"), cPq = cw.addClass("java/util/PriorityQueue");
    uint16_t cDq = cw.addClass("java/util/ArrayDeque"), cLl = cw.addClass("java/util/LinkedList");
    uint16_t cStk = cw.addClass("java/util/Stack"), cVec = cw.addClass("java/util/Vector");
    uint16_t cHt = cw.addClass("java/util/Hashtable"), cWhm = cw.addClass("java/util/WeakHashMap");
    uint16_t cAl = cw.addClass("java/util/ArrayList"), cLhm = cw.addClass("java/util/LinkedHashMap");
    uint16_t cSj = cw.addClass("java/util/StringJoiner"), cObj = cw.addClass("java/lang/Object");
    uint16_t cUoe = cw.addClass("java/lang/UnsupportedOperationException");
    uint16_t cNsee = cw.addClass("java/util/NoSuchElementException");
    uint16_t cIoobe = cw.addClass("java/lang/IndexOutOfBoundsException");

    uint16_t mObjInit = cw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mSysGc = cw.addMember(CP_Methodref, "java/lang/System", "gc", "()V");
    uint16_t mCmpRev = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "reverseOrder", "()Ljava/util/Comparator;");

    // TreeMap
    uint16_t mTmInit = cw.addMember(CP_Methodref, "java/util/TreeMap", "<init>", "()V");
    uint16_t mTmInitCmp = cw.addMember(CP_Methodref, "java/util/TreeMap", "<init>", "(Ljava/util/Comparator;)V");
    uint16_t mTmPut = cw.addMember(CP_Methodref, "java/util/TreeMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mTmFirstK = cw.addMember(CP_Methodref, "java/util/TreeMap", "firstKey", "()Ljava/lang/Object;");
    uint16_t mTmLastK = cw.addMember(CP_Methodref, "java/util/TreeMap", "lastKey", "()Ljava/lang/Object;");
    uint16_t mTmFloorK = cw.addMember(CP_Methodref, "java/util/TreeMap", "floorKey", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mTmCeilK = cw.addMember(CP_Methodref, "java/util/TreeMap", "ceilingKey", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mTmLowK = cw.addMember(CP_Methodref, "java/util/TreeMap", "lowerKey", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mTmHighK = cw.addMember(CP_Methodref, "java/util/TreeMap", "higherKey", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mTmPollFirst = cw.addMember(CP_Methodref, "java/util/TreeMap", "pollFirstEntry", "()Ljava/util/Map$Entry;");
    uint16_t mTmPollLast = cw.addMember(CP_Methodref, "java/util/TreeMap", "pollLastEntry", "()Ljava/util/Map$Entry;");
    uint16_t mTmSub = cw.addMember(CP_Methodref, "java/util/TreeMap", "subMap", "(Ljava/lang/Object;ZLjava/lang/Object;Z)Ljava/util/NavigableMap;");
    uint16_t mTmHead = cw.addMember(CP_Methodref, "java/util/TreeMap", "headMap", "(Ljava/lang/Object;)Ljava/util/SortedMap;");
    uint16_t mTmTail = cw.addMember(CP_Methodref, "java/util/TreeMap", "tailMap", "(Ljava/lang/Object;)Ljava/util/SortedMap;");
    uint16_t mTmDesc = cw.addMember(CP_Methodref, "java/util/TreeMap", "descendingMap", "()Ljava/util/NavigableMap;");
    uint16_t mTmSize = cw.addMember(CP_Methodref, "java/util/TreeMap", "size", "()I");
    uint16_t mMapSize = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "size", "()I");
    uint16_t mNavFirstK = cw.addMember(CP_InterfaceMethodref, "java/util/NavigableMap", "firstKey", "()Ljava/lang/Object;");
    uint16_t mEntKey = cw.addMember(CP_InterfaceMethodref, "java/util/Map$Entry", "getKey", "()Ljava/lang/Object;");
    uint16_t mEntVal = cw.addMember(CP_InterfaceMethodref, "java/util/Map$Entry", "getValue", "()Ljava/lang/Object;");

    // PriorityQueue
    uint16_t mPqInit = cw.addMember(CP_Methodref, "java/util/PriorityQueue", "<init>", "()V");
    uint16_t mPqInitCmp = cw.addMember(CP_Methodref, "java/util/PriorityQueue", "<init>", "(Ljava/util/Comparator;)V");
    uint16_t mPqOffer = cw.addMember(CP_Methodref, "java/util/PriorityQueue", "offer", "(Ljava/lang/Object;)Z");
    uint16_t mPqPoll = cw.addMember(CP_Methodref, "java/util/PriorityQueue", "poll", "()Ljava/lang/Object;");
    uint16_t mPqRemObj = cw.addMember(CP_Methodref, "java/util/PriorityQueue", "remove", "(Ljava/lang/Object;)Z");
    uint16_t mPqToArr = cw.addMember(CP_Methodref, "java/util/PriorityQueue", "toArray", "()[Ljava/lang/Object;");

    // Deque / LinkedList / Stack / Vector / Hashtable / WeakHashMap
    uint16_t mDqInit = cw.addMember(CP_Methodref, "java/util/ArrayDeque", "<init>", "()V");
    uint16_t mDqAddF = cw.addMember(CP_Methodref, "java/util/ArrayDeque", "addFirst", "(Ljava/lang/Object;)V");
    uint16_t mDqAddL = cw.addMember(CP_Methodref, "java/util/ArrayDeque", "addLast", "(Ljava/lang/Object;)V");
    uint16_t mDqDescItr = cw.addMember(CP_Methodref, "java/util/ArrayDeque", "descendingIterator", "()Ljava/util/Iterator;");
    uint16_t mItrNext = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t mLlInit = cw.addMember(CP_Methodref, "java/util/LinkedList", "<init>", "()V");
    uint16_t mLlAdd = cw.addMember(CP_Methodref, "java/util/LinkedList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mLlIdx = cw.addMember(CP_Methodref, "java/util/LinkedList", "indexOf", "(Ljava/lang/Object;)I");
    uint16_t mLlLidx = cw.addMember(CP_Methodref, "java/util/LinkedList", "lastIndexOf", "(Ljava/lang/Object;)I");
    uint16_t mStkInit = cw.addMember(CP_Methodref, "java/util/Stack", "<init>", "()V");
    uint16_t mStkPush = cw.addMember(CP_Methodref, "java/util/Stack", "push", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mStkPop = cw.addMember(CP_Methodref, "java/util/Stack", "pop", "()Ljava/lang/Object;");
    uint16_t mVecInit = cw.addMember(CP_Methodref, "java/util/Vector", "<init>", "()V");
    uint16_t mVecAdd = cw.addMember(CP_Methodref, "java/util/Vector", "add", "(Ljava/lang/Object;)Z");
    uint16_t mVecFirst = cw.addMember(CP_Methodref, "java/util/Vector", "firstElement", "()Ljava/lang/Object;");
    uint16_t mHtInit = cw.addMember(CP_Methodref, "java/util/Hashtable", "<init>", "()V");
    uint16_t mHtPut = cw.addMember(CP_Methodref, "java/util/Hashtable", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mHtGet = cw.addMember(CP_Methodref, "java/util/Hashtable", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mWhmInit = cw.addMember(CP_Methodref, "java/util/WeakHashMap", "<init>", "()V");
    uint16_t mWhmPut = cw.addMember(CP_Methodref, "java/util/WeakHashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mWhmGet = cw.addMember(CP_Methodref, "java/util/WeakHashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mWhmSize = cw.addMember(CP_Methodref, "java/util/WeakHashMap", "size", "()I");
    uint16_t mPutTemp = cw.addMember(CP_Methodref, "Core4CollTest", "putTemp", "(Ljava/util/WeakHashMap;)V");

    // Immutable factories & Sequenced*
    uint16_t mAlInit = cw.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t mAlAdd = cw.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mAlAddF = cw.addMember(CP_Methodref, "java/util/ArrayList", "addFirst", "(Ljava/lang/Object;)V");
    uint16_t mAlGetF = cw.addMember(CP_Methodref, "java/util/ArrayList", "getFirst", "()Ljava/lang/Object;");
    uint16_t mAlGetL = cw.addMember(CP_Methodref, "java/util/ArrayList", "getLast", "()Ljava/lang/Object;");
    uint16_t mAlRev = cw.addMember(CP_Methodref, "java/util/ArrayList", "reversed", "()Ljava/util/List;");
    uint16_t mListCopyOf = cw.addMember(CP_InterfaceMethodref, "java/util/List", "copyOf", "(Ljava/util/Collection;)Ljava/util/List;");
    uint16_t mListAdd = cw.addMember(CP_InterfaceMethodref, "java/util/List", "add", "(Ljava/lang/Object;)Z");
    uint16_t mListGet = cw.addMember(CP_InterfaceMethodref, "java/util/List", "get", "(I)Ljava/lang/Object;");
    uint16_t mSetCopyOf = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "copyOf", "(Ljava/util/Collection;)Ljava/util/Set;");
    uint16_t mSetSize = cw.addMember(CP_InterfaceMethodref, "java/util/Set", "size", "()I");
    uint16_t mMapCopyOf = cw.addMember(CP_InterfaceMethodref, "java/util/Map", "copyOf", "(Ljava/util/Map;)Ljava/util/Map;");
    uint16_t mLhmInit = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "<init>", "()V");
    uint16_t mLhmPutF = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "putFirst", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mLhmPutL = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "putLast", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mLhmFirstE = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "firstEntry", "()Ljava/util/Map$Entry;");
    uint16_t mLhmRev = cw.addMember(CP_Methodref, "java/util/LinkedHashMap", "reversed", "()Ljava/util/SequencedMap;");
    uint16_t mSeqFirstE = cw.addMember(CP_InterfaceMethodref, "java/util/SequencedMap", "firstEntry", "()Ljava/util/Map$Entry;");

    // Optional*, StringJoiner, Objects
    uint16_t mOptOf = cw.addMember(CP_Methodref, "java/util/Optional", "of", "(Ljava/lang/Object;)Ljava/util/Optional;");
    uint16_t mOptEmp = cw.addMember(CP_Methodref, "java/util/Optional", "empty", "()Ljava/util/Optional;");
    uint16_t mOptThrow = cw.addMember(CP_Methodref, "java/util/Optional", "orElseThrow", "()Ljava/lang/Object;");
    uint16_t mOptStream = cw.addMember(CP_Methodref, "java/util/Optional", "stream", "()Ljava/util/stream/Stream;");
    uint16_t mStreamCnt = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "count", "()J");
    uint16_t mOptIOf = cw.addMember(CP_Methodref, "java/util/OptionalInt", "of", "(I)Ljava/util/OptionalInt;");
    uint16_t mOptIStream = cw.addMember(CP_Methodref, "java/util/OptionalInt", "stream", "()Ljava/util/stream/IntStream;");
    uint16_t mIntStrSum = cw.addMember(CP_InterfaceMethodref, "java/util/stream/IntStream", "sum", "()I");
    uint16_t mSjInit3 = cw.addMember(CP_Methodref, "java/util/StringJoiner", "<init>", "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;Ljava/lang/CharSequence;)V");
    uint16_t mSjAdd = cw.addMember(CP_Methodref, "java/util/StringJoiner", "add", "(Ljava/lang/CharSequence;)Ljava/util/StringJoiner;");
    uint16_t mSjMerge = cw.addMember(CP_Methodref, "java/util/StringJoiner", "merge", "(Ljava/util/StringJoiner;)Ljava/util/StringJoiner;");
    uint16_t mSjToStr = cw.addMember(CP_Methodref, "java/util/StringJoiner", "toString", "()Ljava/lang/String;");
    uint16_t mObjElse = cw.addMember(CP_Methodref, "java/util/Objects", "requireNonNullElse", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mObjChkIdx = cw.addMember(CP_Methodref, "java/util/Objects", "checkIndex", "(II)I");
    uint16_t mObjChkRange = cw.addMember(CP_Methodref, "java/util/Objects", "checkFromToIndex", "(III)I");
    uint16_t mObjChkSz = cw.addMember(CP_Methodref, "java/util/Objects", "checkFromIndexSize", "(III)I");
    uint16_t mObjDeepEq = cw.addMember(CP_Methodref, "java/util/Objects", "deepEquals", "(Ljava/lang/Object;Ljava/lang/Object;)Z");
    uint16_t mObjCmp = cw.addMember(CP_Methodref, "java/util/Objects", "compare", "(Ljava/lang/Object;Ljava/lang/Object;Ljava/util/Comparator;)I");

    uint16_t sComma = cw.addString(","), sLb = cw.addString("["), sRb = cw.addString("]");
    uint16_t sA = cw.addString("a"), sB = cw.addString("b"), sC = cw.addString("c"), sExpSj = cw.addString("[a,b,c]");

    {  // putTemp(WeakHashMap): puts a fresh Object() key in its own frame so no C-stack ref survives after return
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xbb, cObj);
      c.put({0x59});
      c.op2(0xb7, mObjInit);
      c.put({0x10, 88});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mWhmPut);
      c.put({0x57, 0xb1});
      cw.addMethod(0x0009, "putTemp", "(Ljava/util/WeakHashMap;)V", 6, 1, std::move(c.b));
    }
    {  // testTreeAndPq(): returns bitmask 0x3F (63)
      ByteBuf c;
      // loc0=score, loc1=tm, loc2=tmRev, loc3=pq
      c.put({0x03, 0x3b});
      // tm = {10:100, 20:200, 30:300, 40:400, 50:500}
      c.op2(0xbb, cTm);
      c.put({0x59});
      c.op2(0xb7, mTmInit);
      c.put({0x4c});
      for (int k : {30, 10, 50, 20, 40}) {
        c.put({0x2b, 0x10, (uint8_t)k});
        c.op2(0xb8, mIntVal);
        c.put({0x11, (uint8_t)((k * 10) >> 8), (uint8_t)(k * 10)});
        c.op2(0xb8, mIntVal);
        c.op2(0xb6, mTmPut);
        c.put({0x57});
      }
      // bit 1: floorKey(25)==20 && ceilingKey(25)==30 && lowerKey(30)==20 && higherKey(30)==40
      c.put({0x2b, 0x10, 25});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mTmFloorK);
      c.op2(0xb6, mIntUnbox);
      c.put({0x2b, 0x10, 25});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mTmCeilK);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2b, 0x10, 30});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mTmLowK);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2b, 0x10, 30});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mTmHighK);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 110});  // 20+30+20+40 = 110
      emitCondInc(c, 0, 0xa0, 1);

      // bit 2: subMap(20,true,40,false).size()==2, headMap(30).size()==2, tailMap(30).size()==3, descendingMap().firstKey()==50
      c.put({0x2b, 0x10, 20});
      c.op2(0xb8, mIntVal);
      c.put({0x04, 0x10, 40});
      c.op2(0xb8, mIntVal);
      c.put({0x03});
      c.op2(0xb6, mTmSub);
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00});
      c.put({0x2b, 0x10, 30});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mTmHead);
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00, 0x60});
      c.put({0x2b, 0x10, 30});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mTmTail);
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00, 0x60});
      c.put({0x2b});
      c.op2(0xb6, mTmDesc);
      c.op2(0xb9, mNavFirstK);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 57});  // 2+2+3+50 = 57
      emitCondInc(c, 0, 0xa0, 2);

      // bit 4: pollFirstEntry().getValue()==100 && pollLastEntry().getKey()==50 && size()==3
      c.put({0x2b});
      c.op2(0xb6, mTmPollFirst);
      c.op2(0xb9, mEntVal);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x2b});
      c.op2(0xb6, mTmPollLast);
      c.op2(0xb9, mEntKey);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2b});
      c.op2(0xb6, mTmSize);
      c.put({0x60, 0x11, 0, 153});  // 100+50+3 = 153
      emitCondInc(c, 0, 0xa0, 4);

      // bit 8: TreeMap with Comparator.reverseOrder(): firstKey()==30, lastKey()==10
      c.op2(0xbb, cTm);
      c.put({0x59});
      c.op2(0xb8, mCmpRev);
      c.op2(0xb7, mTmInitCmp);
      c.put({0x4d});
      for (int k : {10, 30, 20}) {
        c.put({0x2c, 0x10, (uint8_t)k});
        c.op2(0xb8, mIntVal);
        c.put({0x59});
        c.op2(0xb6, mTmPut);
        c.put({0x57});
      }
      c.put({0x2c});
      c.op2(0xb6, mTmFirstK);
      c.op2(0xb6, mIntUnbox);
      c.put({0x2c});
      c.op2(0xb6, mTmLastK);
      c.op2(0xb6, mIntUnbox);
      c.put({0x64, 0x10, 20});  // 30 - 10 = 20
      emitCondInc(c, 0, 0xa0, 8);

      // bit 16: PriorityQueue min-heap + remove(Object) mid-heap + toArray()
      c.op2(0xbb, cPq);
      c.put({0x59});
      c.op2(0xb7, mPqInit);
      c.put({0x4e});
      for (int v : {40, 10, 30, 20, 50}) {
        c.put({0x2d, 0x10, (uint8_t)v});
        c.op2(0xb8, mIntVal);
        c.op2(0xb6, mPqOffer);
        c.put({0x57});
      }
      c.put({0x2d, 0x10, 20});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mPqRemObj);  // removes 20 (true=1)
      c.put({0x2d});
      c.op2(0xb6, mPqToArr);
      c.put({0xbe, 0x60});  // + 4
      c.put({0x2d});
      c.op2(0xb6, mPqPoll);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x2d});
      c.op2(0xb6, mPqPoll);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 45});  // 1 + 4 + 10 + 30 = 45
      emitCondInc(c, 0, 0xa0, 16);

      // bit 32: PriorityQueue with Comparator.reverseOrder() -> max-heap
      c.op2(0xbb, cPq);
      c.put({0x59});
      c.op2(0xb8, mCmpRev);
      c.op2(0xb7, mPqInitCmp);
      c.put({0x4e});
      for (int v : {5, 99, 42}) {
        c.put({0x2d, 0x10, (uint8_t)v});
        c.op2(0xb8, mIntVal);
        c.op2(0xb6, mPqOffer);
        c.put({0x57});
      }
      c.put({0x2d});
      c.op2(0xb6, mPqPoll);
      c.op2(0xb6, mIntUnbox);
      c.put({0x10, 99});
      emitCondInc(c, 0, 0xa0, 32);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "testTreeAndPq", "()I", 10, 5, std::move(c.b));
    }
    {  // testDequesWeakSeqOptObj(): returns bitmask 0x7F (127)
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      // loc0=score, loc1=dq/ll/stk, loc2=whm/al/lhm, loc3=keepKey/sj1, loc4=sj2
      c.put({0x03, 0x3b});

      // bit 1: ArrayDeque descendingIterator + LinkedList indexOf/lastIndexOf + Stack/Vector/Hashtable
      c.op2(0xbb, cDq);
      c.put({0x59});
      c.op2(0xb7, mDqInit);
      c.put({0x4c, 0x2b, 0x10, 20});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mDqAddL);
      c.put({0x2b, 0x10, 10});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mDqAddF);
      c.put({0x2b, 0x10, 30});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mDqAddL);
      c.put({0x2b});
      c.op2(0xb6, mDqDescItr);
      c.op2(0xb9, mItrNext);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);  // 30
      c.op2(0xbb, cLl);
      c.put({0x59});
      c.op2(0xb7, mLlInit);
      c.put({0x4c});
      for (int v : {7, 8, 7}) {
        c.put({0x2b, 0x10, (uint8_t)v});
        c.op2(0xb8, mIntVal);
        c.op2(0xb6, mLlAdd);
        c.put({0x57});
      }
      c.put({0x2b, 0x10, 7});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mLlIdx);  // 0
      c.put({0x60, 0x2b, 0x10, 7});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mLlLidx);  // 2
      c.put({0x60});
      c.op2(0xbb, cStk);
      c.put({0x59});
      c.op2(0xb7, mStkInit);
      c.put({0x4c, 0x2b, 0x10, 11});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mStkPush);
      c.put({0x57, 0x2b});
      c.op2(0xb6, mStkPop);
      c.op2(0xb6, mIntUnbox);  // 11
      c.put({0x60});
      c.op2(0xbb, cVec);
      c.put({0x59});
      c.op2(0xb7, mVecInit);
      c.put({0x4c, 0x2b, 0x10, 5});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mVecAdd);
      c.put({0x57, 0x2b});
      c.op2(0xb6, mVecFirst);
      c.op2(0xb6, mIntUnbox);  // 5
      c.put({0x60});
      c.op2(0xbb, cHt);
      c.put({0x59});
      c.op2(0xb7, mHtInit);
      c.put({0x4c, 0x2b});
      c.op2(0x13, sA);
      c.put({0x10, 4});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mHtPut);
      c.put({0x57, 0x2b});
      c.op2(0x13, sA);
      c.op2(0xb6, mHtGet);
      c.op2(0xb6, mIntUnbox);   // 4
      c.put({0x60, 0x10, 52});  // 30 + 0 + 2 + 11 + 5 + 4 = 52
      emitCondInc(c, 0, 0xa0, 1);

      // bit 2: WeakHashMap GC sweep! keepKey survives, fresh new Object() key is collected on System.gc()!
      c.op2(0xbb, cWhm);
      c.put({0x59});
      c.op2(0xb7, mWhmInit);
      c.put({0x4d});
      c.op2(0xbb, cObj);
      c.put({0x59});
      c.op2(0xb7, mObjInit);
      c.put({0x4e});
      // whm.put(keepKey, 77); whm.put(new Object(), 88);
      c.put({0x2c, 0x2d, 0x10, 77});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mWhmPut);
      c.put({0x57});
      c.put({0x2c});
      c.op2(0xb8, mPutTemp);
      c.op2(0xb8, mSysGc);
      // Verify whm.size() == 1 && whm.get(keepKey) == 77
      c.put({0x2c});
      c.op2(0xb6, mWhmSize);
      c.put({0x2c, 0x2d});
      c.op2(0xb6, mWhmGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 78});  // 1 + 77 = 78
      emitCondInc(c, 0, 0xa0, 2);

      // bit 4: List.copyOf (unmodifiable UOE) + Set.copyOf + Map.copyOf
      c.op2(0xbb, cAl);
      c.put({0x59});
      c.op2(0xb7, mAlInit);
      c.put({0x4d});
      for (int v : {10, 20, 10}) {
        c.put({0x2c, 0x10, (uint8_t)v});
        c.op2(0xb8, mIntVal);
        c.op2(0xb6, mAlAdd);
        c.put({0x57});
      }
      c.put({0x2c});
      c.op2(0xb8, mListCopyOf);
      c.put({0x4c});  // loc1 = immutable copy
      uint16_t t0 = (uint16_t)c.b.size();
      c.put({0x2b, 0x10, 30});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mListAdd);
      c.put({0x02, 0x00, 0x57, 0x03});
      size_t j0 = c.br(0xa7);
      uint16_t e0 = (uint16_t)c.b.size();
      uint16_t h0 = (uint16_t)c.b.size();
      c.put({0x57, 0x04});  // caught UOE -> 1
      c.patchBr(j0, c.b.size());
      ex.push_back({t0, e0, h0, cUoe});
      // + Set.copyOf(al).size() (2) + Map.copyOf(ht).size() (1)
      c.put({0x2c});
      c.op2(0xb8, mSetCopyOf);
      c.op2(0xb9, mSetSize);
      c.put({0x01, 0x00, 0x60});
      c.op2(0xbb, cHt);
      c.put({0x59});
      c.op2(0xb7, mHtInit);
      c.put({0x59});
      c.op2(0x13, sA);
      c.op2(0x13, sB);
      c.op2(0xb6, mHtPut);
      c.put({0x57});
      c.op2(0xb8, mMapCopyOf);
      c.op2(0xb9, mMapSize);
      c.put({0x01, 0x00, 0x60, 0x07});  // 1 + 2 + 1 = 4
      emitCondInc(c, 0, 0xa0, 4);

      // bit 8: Java 21 SequencedCollection (addFirst/getFirst/getLast/reversed) + SequencedMap (putFirst/putLast/firstEntry/reversed)
      c.put({0x2c, 0x10, 99});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mAlAddF);
      c.put({0x2c});
      c.op2(0xb6, mAlGetF);
      c.op2(0xb6, mIntUnbox);  // 99
      c.put({0x2c});
      c.op2(0xb6, mAlGetL);
      c.op2(0xb6, mIntUnbox);  // 10
      c.put({0x60, 0x2c});
      c.op2(0xb6, mAlRev);
      c.put({0x03});
      c.op2(0xb9, mListGet);
      c.put({0x02, 0x00});
      c.op2(0xb6, mIntUnbox);  // 10
      c.put({0x60});
      c.op2(0xbb, cLhm);
      c.put({0x59});
      c.op2(0xb7, mLhmInit);
      c.put({0x4d, 0x2c, 0x10, 1});
      c.op2(0xb8, mIntVal);
      c.put({0x10, 10});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mLhmPutL);
      c.put({0x57, 0x2c, 0x10, 2});
      c.op2(0xb8, mIntVal);
      c.put({0x10, 20});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mLhmPutF);
      c.put({0x57, 0x2c});
      c.op2(0xb6, mLhmFirstE);
      c.op2(0xb9, mEntVal);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);  // 20
      c.put({0x60, 0x2c});
      c.op2(0xb6, mLhmRev);
      c.op2(0xb9, mSeqFirstE);
      c.put({0x01, 0x00});
      c.op2(0xb9, mEntVal);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);       // 10
      c.put({0x60, 0x11, 0, 149});  // 99 + 10 + 10 + 20 + 10 = 149
      emitCondInc(c, 0, 0xa0, 8);

      // bit 16: Optional.stream + Optional.orElseThrow(NSEE) + OptionalInt.stream().sum()
      c.op2(0x13, sA);
      c.op2(0xb8, mOptOf);
      c.op2(0xb6, mOptStream);
      c.op2(0xb9, mStreamCnt);
      c.put({0x01, 0x00, 0x88});  // 1
      c.put({0x10, 41});
      c.op2(0xb8, mOptIOf);
      c.op2(0xb6, mOptIStream);
      c.op2(0xb9, mIntStrSum);
      c.put({0x01, 0x00, 0x60, 0x36, 5});  // loc5 = 42
      uint16_t t1 = (uint16_t)c.b.size();
      c.op2(0xb8, mOptEmp);
      c.op2(0xb6, mOptThrow);
      c.put({0x57, 0x03});
      size_t j1 = c.br(0xa7);
      uint16_t e1 = (uint16_t)c.b.size();
      uint16_t h1 = (uint16_t)c.b.size();
      c.put({0x57, 0x04});  // caught NSEE -> 1
      c.patchBr(j1, c.b.size());
      ex.push_back({t1, e1, h1, cNsee});
      c.put({0x15, 5, 0x60, 0x10, 43});
      emitCondInc(c, 0, 0xa0, 16);

      // bit 32: StringJoiner add + merge + toString == "[a,b,c]"
      c.op2(0xbb, cSj);
      c.put({0x59});
      c.op2(0x13, sComma);
      c.op2(0x13, sLb);
      c.op2(0x13, sRb);
      c.op2(0xb7, mSjInit3);
      c.op2(0x13, sA);
      c.op2(0xb6, mSjAdd);
      c.op2(0x13, sB);
      c.op2(0xb6, mSjAdd);
      c.put({0x4e});
      c.op2(0xbb, cSj);
      c.put({0x59});
      c.op2(0x13, sComma);
      c.op2(0x13, sLb);
      c.op2(0x13, sRb);
      c.op2(0xb7, mSjInit3);
      c.op2(0x13, sC);
      c.op2(0xb6, mSjAdd);
      c.put({0x3a, 4, 0x2d, 0x19, 4});
      c.op2(0xb6, mSjMerge);
      c.op2(0xb6, mSjToStr);
      c.op2(0x13, sExpSj);
      c.op2(0xb6, mStrEq);
      emitCondInc(c, 0, 0x99, 32);

      // bit 64: Objects.requireNonNullElse + checkIndex + checkFromToIndex + checkFromIndexSize + deepEquals + compare
      c.put({0x01});
      c.op2(0x13, sA);
      c.op2(0xb8, mObjElse);
      c.op2(0x13, sA);
      c.op2(0xb6, mStrEq);  // 1
      c.put({0x05, 0x08});
      c.op2(0xb8, mObjChkIdx);  // 2
      c.put({0x60, 0x04, 0x06, 0x08});
      c.op2(0xb8, mObjChkRange);  // 1
      c.put({0x60, 0x05, 0x05, 0x08});
      c.op2(0xb8, mObjChkSz);  // 2
      c.put({0x60});
      // deepEquals(new int[]{1,2}, new int[]{1,2}) -> 1
      c.put({0x05, 0xbc, 10, 0x59, 0x03, 0x04, 0x4f, 0x59, 0x04, 0x05, 0x4f});
      c.put({0x05, 0xbc, 10, 0x59, 0x03, 0x04, 0x4f, 0x59, 0x04, 0x05, 0x4f});
      c.op2(0xb8, mObjDeepEq);
      c.put({0x60});
      // Objects.compare(10, 20, reverseOrder()) -> +1
      c.put({0x10, 10});
      c.op2(0xb8, mIntVal);
      c.put({0x10, 20});
      c.op2(0xb8, mIntVal);
      c.op2(0xb8, mCmpRev);
      c.op2(0xb8, mObjCmp);
      c.put({0x60, 0x36, 5});  // loc5 = 8
      // Objects.checkIndex(5, 5) throws IOOBE -> +1
      uint16_t t2 = (uint16_t)c.b.size();
      c.put({0x08, 0x08});
      c.op2(0xb8, mObjChkIdx);
      c.put({0x57, 0x03});
      size_t j2 = c.br(0xa7);
      uint16_t e2 = (uint16_t)c.b.size();
      uint16_t h2 = (uint16_t)c.b.size();
      c.put({0x57, 0x04});
      c.patchBr(j2, c.b.size());
      ex.push_back({t2, e2, h2, cIoobe});
      c.put({0x15, 5, 0x60, 0x10, 9});  // 1+2+1+2+1+1+1 = 9
      emitCondInc(c, 0, 0xa0, 64);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "testDequesWeakSeqOptObj", "()I", 10, 6, std::move(c.b), std::move(ex));
    }
    auto bytes = cw.finish();
    if (!rt.loadBytes(bytes.data(), bytes.size()))
      return fprintf(stderr, "FAIL Core4CollTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("Core4CollTest");
    if (!runInterpAndJit(rt, tc, "testTreeAndPq", "()I", 63))
      return 1;
    if (!runInterpAndJit(rt, tc, "testDequesWeakSeqOptObj", "()I", 127))
      return 1;
    gHeap.freeAll();
  }

  // C4-2: Math/StrictMath exact/clamp/ulp/nextUp/scalb/getExponent, Integer/Long/Short/Byte unsigned & bit ops,
  //       Character Unicode & surrogates, java.time (ZoneId/ZoneOffset/OffsetDateTime/ZonedDateTime/Month/Year/YearMonth/MonthDay/Clock/ChronoUnit).
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("Core4LangTimeTest", "java/lang/Object");
    uint16_t cArith = cw.addClass("java/lang/ArithmeticException");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    // Math
    uint16_t mAddEx = cw.addMember(CP_Methodref, "java/lang/Math", "addExact", "(II)I");
    uint16_t mSubEx = cw.addMember(CP_Methodref, "java/lang/Math", "subtractExact", "(II)I");
    uint16_t mMulEx = cw.addMember(CP_Methodref, "java/lang/Math", "multiplyExact", "(II)I");
    uint16_t mNegEx = cw.addMember(CP_Methodref, "java/lang/Math", "negateExact", "(I)I");
    uint16_t mToIntEx = cw.addMember(CP_Methodref, "java/lang/Math", "toIntExact", "(J)I");
    uint16_t mCeilDiv = cw.addMember(CP_Methodref, "java/lang/Math", "ceilDiv", "(II)I");
    uint16_t mCeilMod = cw.addMember(CP_Methodref, "java/lang/Math", "ceilMod", "(II)I");
    uint16_t mClampI = cw.addMember(CP_Methodref, "java/lang/Math", "clamp", "(JII)I");
    uint16_t mScalb = cw.addMember(CP_Methodref, "java/lang/Math", "scalb", "(DI)D");
    uint16_t mGetExp = cw.addMember(CP_Methodref, "java/lang/Math", "getExponent", "(D)I");
    uint16_t mNextUp = cw.addMember(CP_Methodref, "java/lang/Math", "nextUp", "(D)D");
    uint16_t mNextDn = cw.addMember(CP_Methodref, "java/lang/Math", "nextDown", "(D)D");
    uint16_t mUlp = cw.addMember(CP_Methodref, "java/lang/Math", "ulp", "(D)D");
    // Integer / Long / Short / Byte
    uint16_t mICmpU = cw.addMember(CP_Methodref, "java/lang/Integer", "compareUnsigned", "(II)I");
    uint16_t mIDivU = cw.addMember(CP_Methodref, "java/lang/Integer", "divideUnsigned", "(II)I");
    uint16_t mIRemU = cw.addMember(CP_Methodref, "java/lang/Integer", "remainderUnsigned", "(II)I");
    uint16_t mIParseU = cw.addMember(CP_Methodref, "java/lang/Integer", "parseUnsignedInt", "(Ljava/lang/String;)I");
    uint16_t mIToHex = cw.addMember(CP_Methodref, "java/lang/Integer", "toHexString", "(I)Ljava/lang/String;");
    uint16_t mIToBin = cw.addMember(CP_Methodref, "java/lang/Integer", "toBinaryString", "(I)Ljava/lang/String;");
    uint16_t mIBitCnt = cw.addMember(CP_Methodref, "java/lang/Integer", "bitCount", "(I)I");
    uint16_t mINlz = cw.addMember(CP_Methodref, "java/lang/Integer", "numberOfLeadingZeros", "(I)I");
    uint16_t mINtz = cw.addMember(CP_Methodref, "java/lang/Integer", "numberOfTrailingZeros", "(I)I");
    uint16_t mIHob = cw.addMember(CP_Methodref, "java/lang/Integer", "highestOneBit", "(I)I");
    uint16_t mILob = cw.addMember(CP_Methodref, "java/lang/Integer", "lowestOneBit", "(I)I");
    uint16_t mIRotL = cw.addMember(CP_Methodref, "java/lang/Integer", "rotateLeft", "(II)I");
    uint16_t mIRevB = cw.addMember(CP_Methodref, "java/lang/Integer", "reverseBytes", "(I)I");
    uint16_t mIParseRad = cw.addMember(CP_Methodref, "java/lang/Integer", "parseInt", "(Ljava/lang/String;I)I");
    uint16_t mLBitCnt = cw.addMember(CP_Methodref, "java/lang/Long", "bitCount", "(J)I");
    uint16_t mLRevB = cw.addMember(CP_Methodref, "java/lang/Long", "reverseBytes", "(J)J");
    uint16_t mBToUI = cw.addMember(CP_Methodref, "java/lang/Byte", "toUnsignedInt", "(B)I");
    uint16_t mSRevB = cw.addMember(CP_Methodref, "java/lang/Short", "reverseBytes", "(S)S");
    // Character
    uint16_t mChToChars = cw.addMember(CP_Methodref, "java/lang/Character", "toChars", "(I)[C");
    uint16_t mChIsPair = cw.addMember(CP_Methodref, "java/lang/Character", "isSurrogatePair", "(CC)Z");
    uint16_t mChToCp = cw.addMember(CP_Methodref, "java/lang/Character", "toCodePoint", "(CC)I");
    uint16_t mChCpAt = cw.addMember(CP_Methodref, "java/lang/Character", "codePointAt", "([CI)I");
    uint16_t mChDig = cw.addMember(CP_Methodref, "java/lang/Character", "digit", "(CI)I");
    uint16_t mChForDig = cw.addMember(CP_Methodref, "java/lang/Character", "forDigit", "(II)C");
    uint16_t mChUpper = cw.addMember(CP_Methodref, "java/lang/Character", "toUpperCase", "(C)C");
    // java.time
    uint16_t mZidOf = cw.addMember(CP_Methodref, "java/time/ZoneId", "of", "(Ljava/lang/String;)Ljava/time/ZoneId;");
    uint16_t mZoffOfH = cw.addMember(CP_Methodref, "java/time/ZoneOffset", "ofHours", "(I)Ljava/time/ZoneOffset;");
    uint16_t mZoffSec = cw.addMember(CP_Methodref, "java/time/ZoneOffset", "getTotalSeconds", "()I");
    uint16_t fZoffUtc = cw.addMember(CP_Fieldref, "java/time/ZoneOffset", "UTC", "Ljava/time/ZoneOffset;");
    uint16_t mOdtParse = cw.addMember(CP_Methodref, "java/time/OffsetDateTime", "parse", "(Ljava/lang/CharSequence;)Ljava/time/OffsetDateTime;");
    uint16_t mOdtWith = cw.addMember(CP_Methodref, "java/time/OffsetDateTime", "withOffsetSameInstant", "(Ljava/time/ZoneOffset;)Ljava/time/OffsetDateTime;");
    uint16_t mOdtHour = cw.addMember(CP_Methodref, "java/time/OffsetDateTime", "getHour", "()I");
    uint16_t mOdtToInst = cw.addMember(CP_Methodref, "java/time/OffsetDateTime", "toInstant", "()Ljava/time/Instant;");
    uint16_t mInstAtZ = cw.addMember(CP_Methodref, "java/time/Instant", "atZone", "(Ljava/time/ZoneId;)Ljava/time/ZonedDateTime;");
    uint16_t mZdtHour = cw.addMember(CP_Methodref, "java/time/ZonedDateTime", "getHour", "()I");
    uint16_t mMonthOf = cw.addMember(CP_Methodref, "java/time/Month", "of", "(I)Ljava/time/Month;");
    uint16_t mMonthLen = cw.addMember(CP_Methodref, "java/time/Month", "length", "(Z)I");
    uint16_t mYearOf = cw.addMember(CP_Methodref, "java/time/Year", "of", "(I)Ljava/time/Year;");
    uint16_t mYearLeap = cw.addMember(CP_Methodref, "java/time/Year", "isLeap", "()Z");
    uint16_t mYmOf = cw.addMember(CP_Methodref, "java/time/YearMonth", "of", "(II)Ljava/time/YearMonth;");
    uint16_t mYmLen = cw.addMember(CP_Methodref, "java/time/YearMonth", "lengthOfMonth", "()I");
    uint16_t mMdOf = cw.addMember(CP_Methodref, "java/time/MonthDay", "of", "(II)Ljava/time/MonthDay;");
    uint16_t mMdValid = cw.addMember(CP_Methodref, "java/time/MonthDay", "isValidYear", "(I)Z");
    uint16_t mClkFix = cw.addMember(CP_Methodref, "java/time/Clock", "fixed", "(Ljava/time/Instant;Ljava/time/ZoneId;)Ljava/time/Clock;");
    uint16_t mClkMs = cw.addMember(CP_Methodref, "java/time/Clock", "millis", "()J");
    uint16_t mInstEpS = cw.addMember(CP_Methodref, "java/time/Instant", "ofEpochSecond", "(J)Ljava/time/Instant;");
    uint16_t mLdOf = cw.addMember(CP_Methodref, "java/time/LocalDate", "of", "(III)Ljava/time/LocalDate;");
    uint16_t fCuDays = cw.addMember(CP_Fieldref, "java/time/temporal/ChronoUnit", "DAYS", "Ljava/time/temporal/ChronoUnit;");
    uint16_t fCuMonths = cw.addMember(CP_Fieldref, "java/time/temporal/ChronoUnit", "MONTHS", "Ljava/time/temporal/ChronoUnit;");
    uint16_t mCuBetw = cw.addMember(CP_Methodref, "java/time/temporal/ChronoUnit", "between", "(Ljava/time/temporal/Temporal;Ljava/time/temporal/Temporal;)J");

    uint16_t iMax = cw.addInt(INT32_MAX), iMin = cw.addInt(INT32_MIN), iBigHex = cw.addInt(0x12345678), iSwapped = cw.addInt(0x78563412);
    uint16_t iEmoji = cw.addInt(0x1F600);
    uint16_t lOver = cw.addLong((int64_t)INT32_MAX + 1LL), lPat = cw.addLong(0x0102030405060708LL), lRev = cw.addLong(0x0807060504030201LL);
    uint16_t lEpoch = cw.addLong(1700000000LL);
    uint16_t dThree = cw.addDouble(3.0), dTwelve = cw.addDouble(12.0), dEight = cw.addDouble(8.0);
    uint16_t sU32 = cw.addString("3000000000"), sFf = cw.addString("ff"), sBin10 = cw.addString("1010");
    uint16_t sOdt = cw.addString("2024-06-15T10:30:00+02:00"), sTokyo = cw.addString("Asia/Tokyo");

    {  // testAll(): returns bitmask 0x3F (63)
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      c.put({0x03, 0x3b});

      // bit 1: Math exact overflow catches (addExact, subtractExact, multiplyExact, negateExact, toIntExact)
      c.put({0x03, 0x3c});  // loc1 = 0
      auto addOvCatch = [&](auto emitBody) {
        uint16_t ts = (uint16_t)c.b.size();
        emitBody();
        c.put({0x57, 0x03});
        size_t jmp = c.br(0xa7);
        uint16_t te = (uint16_t)c.b.size();
        uint16_t th = (uint16_t)c.b.size();
        c.put({0x57, 0x04});
        c.patchBr(jmp, c.b.size());
        ex.push_back({ts, te, th, cArith});
        c.put({0x1b, 0x60, 0x3c});  // loc1 += caught
      };
      addOvCatch([&] { c.op2(0x13, iMax); c.put({0x04}); c.op2(0xb8, mAddEx); });
      addOvCatch([&] { c.op2(0x13, iMin); c.put({0x04}); c.op2(0xb8, mSubEx); });
      addOvCatch([&] { c.op2(0x13, iMax); c.put({0x05}); c.op2(0xb8, mMulEx); });
      addOvCatch([&] { c.op2(0x13, iMin); c.op2(0xb8, mNegEx); });
      addOvCatch([&] { c.op2(0x14, lOver); c.op2(0xb8, mToIntEx); });
      c.put({0x1b, 0x08});  // 5 caught
      emitCondInc(c, 0, 0xa0, 1);

      // bit 2: Math ceilDiv/ceilMod/clamp/scalb/getExponent/nextUp/nextDown/ulp
      c.put({0x10, 7, 0x06});
      c.op2(0xb8, mCeilDiv);  // 3
      c.put({0x10, 7, 0x06});
      c.op2(0xb8, mCeilMod);  // -2
      c.put({0x60, 0x10, 50, 0x85, 0x03, 0x10, 10});
      c.op2(0xb8, mClampI);  // 10
      c.put({0x60});
      c.op2(0x14, dThree);
      c.put({0x05});
      c.op2(0xb8, mScalb);  // 12.0
      c.op2(0x14, dTwelve);
      c.put({0x97});  // dcmpl == 0
      size_t okScalb = c.br(0x9a);
      c.put({0x04, 0x60});
      c.patchBr(okScalb, c.b.size());
      c.op2(0x14, dEight);
      c.op2(0xb8, mGetExp);  // 3
      c.put({0x60});
      // nextDown(nextUp(3.0)) == 3.0 && ulp(3.0) > 0.0
      c.op2(0x14, dThree);
      c.op2(0xb8, mNextUp);
      c.op2(0xb8, mNextDn);
      c.op2(0x14, dThree);
      c.put({0x97});
      size_t okNext = c.br(0x9a);
      c.put({0x04, 0x60});
      c.patchBr(okNext, c.b.size());
      c.op2(0x14, dThree);
      c.op2(0xb8, mUlp);
      c.put({0x0e, 0x98});  // dcmpg 0.0 > 0
      size_t okUlp = c.br(0x9e);
      c.put({0x04, 0x60});
      c.patchBr(okUlp, c.b.size());
      c.put({0x10, 17});  // 3 + (-2) + 10 + 1 + 3 + 1 + 1 = 17
      emitCondInc(c, 0, 0xa0, 2);

      // bit 4: Integer / Long / Short / Byte unsigned & bit ops
      c.put({0x02, 0x04});  // compareUnsigned(-1, 1) == 1
      c.op2(0xb8, mICmpU);
      c.op2(0x13, sU32);
      c.op2(0xb8, mIParseU);
      c.put({0x10, 10});
      c.op2(0xb8, mIDivU);
      c.put({0x11, 0x03, 0xe8});  // / 1000 -> 300000000 -> rem 1000 == 0
      c.op2(0xb8, mIRemU);
      c.put({0x60});  // +0
      c.put({0x10, 0x2a});
      c.op2(0xb8, mIBitCnt);  // 3
      c.put({0x60, 0x10, 0x10});
      c.op2(0xb8, mINlz);  // 27
      c.put({0x60, 0x10, 0x18});
      c.op2(0xb8, mINtz);  // 3
      c.put({0x60, 0x10, 0x2a});
      c.op2(0xb8, mIHob);  // 32
      c.put({0x60, 0x10, 0x2a});
      c.op2(0xb8, mILob);  // 2
      c.put({0x60, 0x04, 0x06});
      c.op2(0xb8, mIRotL);  // 8
      c.put({0x60});
      c.op2(0x13, iBigHex);
      c.op2(0xb8, mIRevB);
      c.op2(0x13, iSwapped);
      size_t okRevI = c.br(0xa0);
      c.put({0x04, 0x60});
      c.patchBr(okRevI, c.b.size());
      c.op2(0x13, sFf);
      c.put({0x10, 16});
      c.op2(0xb8, mIParseRad);  // 255
      c.put({0x11, 0, 255});
      size_t okPr = c.br(0xa0);
      c.put({0x04, 0x60});
      c.patchBr(okPr, c.b.size());
      c.put({0x11, 0, 255});
      c.op2(0xb8, mIToHex);
      c.op2(0x13, sFf);
      c.op2(0xb6, mStrEq);
      c.put({0x60, 0x10, 10});
      c.op2(0xb8, mIToBin);
      c.op2(0x13, sBin10);
      c.op2(0xb6, mStrEq);
      c.put({0x60});
      c.op2(0x14, lPat);
      c.op2(0xb8, mLRevB);
      c.op2(0x14, lRev);
      c.put({0x94});  // lcmp == 0
      size_t okRevL = c.br(0x9a);
      c.put({0x04, 0x60});
      c.patchBr(okRevL, c.b.size());
      c.op2(0x14, lPat);
      c.op2(0xb8, mLBitCnt);  // popcount(0x0102030405060708) = 1+1+2+1+2+2+3+1 = 13
      c.put({0x60, 0x02});
      c.op2(0xb8, mBToUI);  // 255
      c.put({0x60, 0x11, 0x01, 0x02});
      c.op2(0xb8, mSRevB);              // 0x0201 = 513
      c.put({0x60, 0x11, 0x03, 0x5c});  // 1+3+27+3+32+2+8+1+1+1+1+1+13+255+513 = 862 (0x35e)
      // Wait: double-check sum: 1+3=4, +27=31, +3=34, +32=66, +2=68, +8=76, +1+1+1+1+1=81, +13=94, +255=349, +513=862!
      c.b[c.b.size() - 1] = (uint8_t)(862 & 0xff);
      c.b[c.b.size() - 2] = (uint8_t)(862 >> 8);
      emitCondInc(c, 0, 0xa0, 4);

      // bit 8: Character surrogates & digit/case
      c.op2(0x13, iEmoji);
      c.op2(0xb8, mChToChars);
      c.put({0x4c});  // loc1 = char[2]
      c.put({0x2b, 0xbe, 0x2b, 0x03, 0x34, 0x2b, 0x04, 0x34});
      c.op2(0xb8, mChIsPair);  // 1
      c.put({0x60, 0x2b, 0x03, 0x34, 0x2b, 0x04, 0x34});
      c.op2(0xb8, mChToCp);
      c.op2(0x13, iEmoji);
      size_t okCp1 = c.br(0xa0);
      c.put({0x04, 0x60});
      c.patchBr(okCp1, c.b.size());
      c.put({0x2b, 0x03});
      c.op2(0xb8, mChCpAt);
      c.op2(0x13, iEmoji);
      size_t okCp2 = c.br(0xa0);
      c.put({0x04, 0x60});
      c.patchBr(okCp2, c.b.size());
      c.put({0x10, 'f', 0x10, 16});
      c.op2(0xb8, mChDig);  // 15
      c.put({0x60, 0x10, 15, 0x10, 16});
      c.op2(0xb8, mChForDig);  // 'f' (102)
      c.put({0x60, 0x10, 'a'});
      c.op2(0xb8, mChUpper);        // 'A' (65)
      c.put({0x60, 0x11, 0, 187});  // 2 + 1 + 1 + 1 + 15 + 102 + 65 = 187
      emitCondInc(c, 0, 0xa0, 8);

      // bit 16: ZoneId, ZoneOffset, OffsetDateTime, ZonedDateTime
      c.put({0x05});
      c.op2(0xb8, mZoffOfH);
      c.op2(0xb6, mZoffSec);  // 7200
      c.op2(0x13, sOdt);
      c.op2(0xb8, mOdtParse);  // 10:30+02:00 (= 08:30Z)
      c.put({0x59});
      c.op2(0xb2, fZoffUtc);
      c.op2(0xb6, mOdtWith);
      c.op2(0xb6, mOdtHour);  // 8
      c.put({0x5f});          // swap odt, 8
      c.op2(0xb6, mOdtToInst);
      c.op2(0x13, sTokyo);
      c.op2(0xb8, mZidOf);  // Asia/Tokyo (+09:00) -> 08:30Z + 9h = 17:30
      c.op2(0xb6, mInstAtZ);
      c.op2(0xb6, mZdtHour);  // 17
      c.put({0x60, 0x60});
      c.put({0x11, (uint8_t)(7225 >> 8), (uint8_t)(7225 & 0xff)});  // 7200 + 8 + 17 = 7225
      emitCondInc(c, 0, 0xa0, 16);

      // bit 32: Month, Year, YearMonth, MonthDay, Clock.fixed, ChronoUnit.DAYS/MONTHS.between
      c.put({0x05});
      c.op2(0xb8, mMonthOf);
      c.put({0x04});
      c.op2(0xb6, mMonthLen);  // Feb leap = 29
      c.put({0x11, (uint8_t)(2024 >> 8), (uint8_t)(2024 & 0xff)});
      c.op2(0xb8, mYearOf);
      c.op2(0xb6, mYearLeap);  // 1
      c.put({0x60, 0x11, (uint8_t)(2023 >> 8), (uint8_t)(2023 & 0xff), 0x05});
      c.op2(0xb8, mYmOf);
      c.op2(0xb6, mYmLen);  // Feb 2023 = 28
      c.put({0x60, 0x05, 0x10, 29});
      c.op2(0xb8, mMdOf);
      c.put({0x11, (uint8_t)(2024 >> 8), (uint8_t)(2024 & 0xff)});
      c.op2(0xb6, mMdValid);  // 1
      c.put({0x60});
      c.op2(0x14, lEpoch);
      c.op2(0xb8, mInstEpS);
      c.op2(0xb2, fZoffUtc);
      c.op2(0xb8, mClkFix);
      c.op2(0xb6, mClkMs);
      c.op2(0x14, lEpoch);
      c.put({0x11, 0x03, 0xe8, 0x85, 0x69, 0x94});  // millis == epoch * 1000
      size_t okClk = c.br(0x9a);
      c.put({0x04, 0x60});
      c.patchBr(okClk, c.b.size());
      // ChronoUnit.DAYS.between(2024-01-01, 2024-03-01) == 60 (leap year!) + MONTHS.between == 2
      c.op2(0xb2, fCuDays);
      c.put({0x11, (uint8_t)(2024 >> 8), (uint8_t)(2024 & 0xff), 0x04, 0x04});
      c.op2(0xb8, mLdOf);
      c.put({0x11, (uint8_t)(2024 >> 8), (uint8_t)(2024 & 0xff), 0x06, 0x04});
      c.op2(0xb8, mLdOf);
      c.op2(0xb6, mCuBetw);
      c.put({0x88, 0x60});  // + 60
      c.op2(0xb2, fCuMonths);
      c.put({0x11, (uint8_t)(2024 >> 8), (uint8_t)(2024 & 0xff), 0x04, 0x04});
      c.op2(0xb8, mLdOf);
      c.put({0x11, (uint8_t)(2024 >> 8), (uint8_t)(2024 & 0xff), 0x06, 0x04});
      c.op2(0xb8, mLdOf);
      c.op2(0xb6, mCuBetw);
      c.put({0x88, 0x60, 0x10, 122});  // 29 + 1 + 28 + 1 + 1 + 60 + 2 = 122
      emitCondInc(c, 0, 0xa0, 32);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "testAll", "()I", 12, 4, std::move(c.b), std::move(ex));
    }
    auto bytes = cw.finish();
    if (!rt.loadBytes(bytes.data(), bytes.size()))
      return fprintf(stderr, "FAIL Core4LangTimeTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("Core4LangTimeTest");
    if (!runInterpAndJit(rt, tc, "testAll", "()I", 63))
      return 1;
    gHeap.freeAll();
  }

  // C4-3: java.util.function combinators (Function/Predicate/Consumer/BiFunction/BiPredicate/BinaryOperator),
  //       CopyOnWriteArrayList, ConcurrentLinkedQueue, ReentrantReadWriteLock, CyclicBarrier,
  //       LongAdder/DoubleAdder, Atomic*Array, ScheduledExecutorService.
  {
    JvmRuntime rt;
    initRuntimeStreams(rt);
    ClassWriter cw("Core4FuncConcTest", "java/lang/Object");
    uint16_t mLmf = cw.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                 "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;"
                                 "Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)"
                                 "Ljava/lang/invoke/CallSite;");
    uint16_t mhLmf = cw.addMethodHandle(6, mLmf);
    uint16_t mtFn = cw.addMethodType("(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mtPred = cw.addMethodType("(Ljava/lang/Object;)Z");
    uint16_t mtCons = cw.addMethodType("(Ljava/lang/Object;)V");
    uint16_t mtRun = cw.addMethodType("()V");
    uint16_t mtCall = cw.addMethodType("()Ljava/lang/Object;");

    uint16_t mhAdd1 = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamAdd1", "(Ljava/lang/Object;)Ljava/lang/Object;"));
    uint16_t mhMul2 = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamMul2", "(Ljava/lang/Object;)Ljava/lang/Object;"));
    uint16_t mhEven = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamEven", "(Ljava/lang/Object;)Z"));
    uint16_t mhGt5 = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamGt5", "(Ljava/lang/Object;)Z"));
    uint16_t mhAcc = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamAcc", "([ILjava/lang/Object;)V"));
    uint16_t mhBarTask = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamBarTask", "(Ljava/util/concurrent/CyclicBarrier;Ljava/util/concurrent/atomic/LongAdder;)V"));
    uint16_t mhBarAct = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamBarAct", "(Ljava/util/concurrent/atomic/LongAdder;)V"));
    uint16_t mhSchedCall = cw.addMethodHandle(6, cw.addMember(CP_Methodref, "Core4FuncConcTest", "lamSchedCall", "()Ljava/lang/Object;"));

    uint16_t idAdd1 = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtFn, mhAdd1, mtFn}), "apply", "()Ljava/util/function/Function;");
    uint16_t idMul2 = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtFn, mhMul2, mtFn}), "apply", "()Ljava/util/function/Function;");
    uint16_t idEven = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtPred, mhEven, mtPred}), "test", "()Ljava/util/function/Predicate;");
    uint16_t idGt5 = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtPred, mhGt5, mtPred}), "test", "()Ljava/util/function/Predicate;");
    uint16_t idAcc = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtCons, mhAcc, mtCons}), "accept", "([I)Ljava/util/function/Consumer;");
    uint16_t idBarTask = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtRun, mhBarTask, mtRun}), "run", "(Ljava/util/concurrent/CyclicBarrier;Ljava/util/concurrent/atomic/LongAdder;)Ljava/lang/Runnable;");
    uint16_t idBarAct = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtRun, mhBarAct, mtRun}), "run", "(Ljava/util/concurrent/atomic/LongAdder;)Ljava/lang/Runnable;");
    uint16_t idSchedCall = cw.addInvokeDynamic(cw.addBootstrapMethod(mhLmf, {mtCall, mhSchedCall, mtCall}), "call", "()Ljava/util/concurrent/Callable;");

    uint16_t mIntVal = cw.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t mIntUnbox = cw.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");
    uint16_t mFnAndThen = cw.addMember(CP_InterfaceMethodref, "java/util/function/Function", "andThen", "(Ljava/util/function/Function;)Ljava/util/function/Function;");
    uint16_t mFnComp = cw.addMember(CP_InterfaceMethodref, "java/util/function/Function", "compose", "(Ljava/util/function/Function;)Ljava/util/function/Function;");
    uint16_t mFnId = cw.addMember(CP_InterfaceMethodref, "java/util/function/Function", "identity", "()Ljava/util/function/Function;");
    uint16_t mFnApply = cw.addMember(CP_InterfaceMethodref, "java/util/function/Function", "apply", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mPrAnd = cw.addMember(CP_InterfaceMethodref, "java/util/function/Predicate", "and", "(Ljava/util/function/Predicate;)Ljava/util/function/Predicate;");
    uint16_t mPrNeg = cw.addMember(CP_InterfaceMethodref, "java/util/function/Predicate", "negate", "()Ljava/util/function/Predicate;");
    uint16_t mPrNot = cw.addMember(CP_InterfaceMethodref, "java/util/function/Predicate", "not", "(Ljava/util/function/Predicate;)Ljava/util/function/Predicate;");
    uint16_t mPrEq = cw.addMember(CP_InterfaceMethodref, "java/util/function/Predicate", "isEqual", "(Ljava/lang/Object;)Ljava/util/function/Predicate;");
    uint16_t mPrTest = cw.addMember(CP_InterfaceMethodref, "java/util/function/Predicate", "test", "(Ljava/lang/Object;)Z");
    uint16_t mCoAndThen = cw.addMember(CP_InterfaceMethodref, "java/util/function/Consumer", "andThen", "(Ljava/util/function/Consumer;)Ljava/util/function/Consumer;");
    uint16_t mCoAccept = cw.addMember(CP_InterfaceMethodref, "java/util/function/Consumer", "accept", "(Ljava/lang/Object;)V");
    uint16_t mCmpNat = cw.addMember(CP_InterfaceMethodref, "java/util/Comparator", "naturalOrder", "()Ljava/util/Comparator;");
    uint16_t mBoMaxBy = cw.addMember(CP_InterfaceMethodref, "java/util/function/BinaryOperator", "maxBy", "(Ljava/util/Comparator;)Ljava/util/function/BinaryOperator;");
    uint16_t mBoApply = cw.addMember(CP_InterfaceMethodref, "java/util/function/BinaryOperator", "apply", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");

    uint16_t cCow = cw.addClass("java/util/concurrent/CopyOnWriteArrayList");
    uint16_t cClq = cw.addClass("java/util/concurrent/ConcurrentLinkedQueue");
    uint16_t cRwl = cw.addClass("java/util/concurrent/locks/ReentrantReadWriteLock");
    uint16_t cCb = cw.addClass("java/util/concurrent/CyclicBarrier");
    uint16_t cLa = cw.addClass("java/util/concurrent/atomic/LongAdder");
    uint16_t cDa = cw.addClass("java/util/concurrent/atomic/DoubleAdder");
    uint16_t cAia = cw.addClass("java/util/concurrent/atomic/AtomicIntegerArray");
    uint16_t cAla = cw.addClass("java/util/concurrent/atomic/AtomicLongArray");
    uint16_t cAra = cw.addClass("java/util/concurrent/atomic/AtomicReferenceArray");
    uint16_t cThr = cw.addClass("java/lang/Thread");

    uint16_t mCowInit = cw.addMember(CP_Methodref, "java/util/concurrent/CopyOnWriteArrayList", "<init>", "()V");
    uint16_t mCowAdd = cw.addMember(CP_Methodref, "java/util/concurrent/CopyOnWriteArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t mCowAddAbs = cw.addMember(CP_Methodref, "java/util/concurrent/CopyOnWriteArrayList", "addIfAbsent", "(Ljava/lang/Object;)Z");
    uint16_t mCowItr = cw.addMember(CP_Methodref, "java/util/concurrent/CopyOnWriteArrayList", "iterator", "()Ljava/util/Iterator;");
    uint16_t mItrHas = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "hasNext", "()Z");
    uint16_t mItrNext = cw.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t mClqInit = cw.addMember(CP_Methodref, "java/util/concurrent/ConcurrentLinkedQueue", "<init>", "()V");
    uint16_t mClqOffer = cw.addMember(CP_Methodref, "java/util/concurrent/ConcurrentLinkedQueue", "offer", "(Ljava/lang/Object;)Z");
    uint16_t mClqPoll = cw.addMember(CP_Methodref, "java/util/concurrent/ConcurrentLinkedQueue", "poll", "()Ljava/lang/Object;");
    uint16_t mRwlInit = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantReadWriteLock", "<init>", "()V");
    uint16_t mRwlR = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantReadWriteLock", "readLock", "()Ljava/util/concurrent/locks/ReentrantReadWriteLock$ReadLock;");
    uint16_t mRwlW = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantReadWriteLock", "writeLock", "()Ljava/util/concurrent/locks/ReentrantReadWriteLock$WriteLock;");
    uint16_t mRwlRcnt = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantReadWriteLock", "getReadLockCount", "()I");
    uint16_t mRwlWcnt = cw.addMember(CP_Methodref, "java/util/concurrent/locks/ReentrantReadWriteLock", "getWriteHoldCount", "()I");
    uint16_t mLkLock = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/locks/Lock", "lock", "()V");
    uint16_t mLkUnlock = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/locks/Lock", "unlock", "()V");
    uint16_t mCbInit = cw.addMember(CP_Methodref, "java/util/concurrent/CyclicBarrier", "<init>", "(ILjava/lang/Runnable;)V");
    uint16_t mCbAwait = cw.addMember(CP_Methodref, "java/util/concurrent/CyclicBarrier", "await", "()I");
    uint16_t mLaInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/LongAdder", "<init>", "()V");
    uint16_t mLaAdd = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/LongAdder", "add", "(J)V");
    uint16_t mLaInc = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/LongAdder", "increment", "()V");
    uint16_t mLaSum = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/LongAdder", "sum", "()J");
    uint16_t mDaInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/DoubleAdder", "<init>", "()V");
    uint16_t mDaAdd = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/DoubleAdder", "add", "(D)V");
    uint16_t mDaSum = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/DoubleAdder", "sum", "()D");
    uint16_t mAiaInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicIntegerArray", "<init>", "(I)V");
    uint16_t mAiaAdd = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicIntegerArray", "addAndGet", "(II)I");
    uint16_t mAiaCas = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicIntegerArray", "compareAndSet", "(III)Z");
    uint16_t mAlaInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicLongArray", "<init>", "(I)V");
    uint16_t mAlaAdd = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicLongArray", "addAndGet", "(IJ)J");
    uint16_t mAraInit = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicReferenceArray", "<init>", "(I)V");
    uint16_t mAraSet = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicReferenceArray", "set", "(ILjava/lang/Object;)V");
    uint16_t mAraGet = cw.addMember(CP_Methodref, "java/util/concurrent/atomic/AtomicReferenceArray", "get", "(I)Ljava/lang/Object;");
    uint16_t mThrInit = cw.addMember(CP_Methodref, "java/lang/Thread", "<init>", "(Ljava/lang/Runnable;)V");
    uint16_t mThrStart = cw.addMember(CP_Methodref, "java/lang/Thread", "start", "()V");
    uint16_t mThrJoin = cw.addMember(CP_Methodref, "java/lang/Thread", "join", "()V");
    uint16_t mNewSched = cw.addMember(CP_Methodref, "java/util/concurrent/Executors", "newScheduledThreadPool", "(I)Ljava/util/concurrent/ScheduledExecutorService;");
    uint16_t mSchedCall = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/ScheduledExecutorService", "schedule", "(Ljava/util/concurrent/Callable;JLjava/util/concurrent/TimeUnit;)Ljava/util/concurrent/ScheduledFuture;");
    uint16_t mExecShut = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/ScheduledExecutorService", "shutdown", "()V");
    uint16_t mFutGet = cw.addMember(CP_InterfaceMethodref, "java/util/concurrent/Future", "get", "()Ljava/lang/Object;");
    uint16_t fTuMs = cw.addMember(CP_Fieldref, "java/util/concurrent/TimeUnit", "MILLISECONDS", "Ljava/util/concurrent/TimeUnit;");
    uint16_t dTwoHalf = cw.addDouble(2.5), dOneHalf = cw.addDouble(1.5);

    // Lambda helper bodies
    {  // lamAdd1(Object x) -> x + 1
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mIntUnbox);
      c.put({0x04, 0x60});
      c.op2(0xb8, mIntVal);
      c.put({0xb0});
      cw.addMethod(0x0009, "lamAdd1", "(Ljava/lang/Object;)Ljava/lang/Object;", 4, 1, std::move(c.b));
    }
    {  // lamMul2(Object x) -> x * 2
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mIntUnbox);
      c.put({0x05, 0x68});
      c.op2(0xb8, mIntVal);
      c.put({0xb0});
      cw.addMethod(0x0009, "lamMul2", "(Ljava/lang/Object;)Ljava/lang/Object;", 4, 1, std::move(c.b));
    }
    {  // lamEven(Object x) -> (x & 1) == 0
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mIntUnbox);
      c.put({0x04, 0x7e});
      size_t nz = c.br(0x9a);
      c.put({0x04, 0xac});
      c.patchBr(nz, c.b.size());
      c.put({0x03, 0xac});
      cw.addMethod(0x0009, "lamEven", "(Ljava/lang/Object;)Z", 4, 1, std::move(c.b));
    }
    {  // lamGt5(Object x) -> x > 5
      ByteBuf c;
      c.put({0x2a});
      c.op2(0xb6, mIntUnbox);
      c.put({0x08});
      size_t le = c.br(0xa4);
      c.put({0x04, 0xac});
      c.patchBr(le, c.b.size());
      c.put({0x03, 0xac});
      cw.addMethod(0x0009, "lamGt5", "(Ljava/lang/Object;)Z", 4, 1, std::move(c.b));
    }
    {  // lamAcc(int[] acc, Object x) { acc[0] += (Integer)x; }
      ByteBuf c;
      c.put({0x2a, 0x03, 0x2a, 0x03, 0x2e, 0x2b});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x4f, 0xb1});
      cw.addMethod(0x0009, "lamAcc", "([ILjava/lang/Object;)V", 5, 2, std::move(c.b));
    }
    {  // lamBarTask(CyclicBarrier cb, LongAdder la) { la.increment(); cb.await(); }
      ByteBuf c;
      c.put({0x2b});
      c.op2(0xb6, mLaInc);
      c.put({0x2a});
      c.op2(0xb6, mCbAwait);
      c.put({0x57, 0xb1});
      cw.addMethod(0x0009, "lamBarTask", "(Ljava/util/concurrent/CyclicBarrier;Ljava/util/concurrent/atomic/LongAdder;)V", 4, 2, std::move(c.b));
    }
    {  // lamBarAct(LongAdder la) { la.add(100L); }
      ByteBuf c;
      c.put({0x2a, 0x10, 100, 0x85});
      c.op2(0xb6, mLaAdd);
      c.put({0xb1});
      cw.addMethod(0x0009, "lamBarAct", "(Ljava/util/concurrent/atomic/LongAdder;)V", 4, 1, std::move(c.b));
    }
    {  // lamSchedCall() -> Integer.valueOf(77)
      ByteBuf c;
      c.put({0x10, 77});
      c.op2(0xb8, mIntVal);
      c.put({0xb0});
      cw.addMethod(0x0009, "lamSchedCall", "()Ljava/lang/Object;", 2, 0, std::move(c.b));
    }
    {  // testFuncAndConc(): returns bitmask 0x3F (63)
      ByteBuf c;
      // loc0=score, loc1..5 scratch
      c.put({0x03, 0x3b});

      // bit 1: Function.andThen / compose / identity + Predicate.and / negate / not / isEqual + Consumer.andThen + BinaryOperator.maxBy
      // add1.andThen(mul2).apply(3) == 8, add1.compose(mul2).apply(3) == 7, identity.apply(5) == 5
      c.op2(0xba, idAdd1);
      c.put({0x00, 0x00});
      c.op2(0xba, idMul2);
      c.put({0x00, 0x00});
      c.op2(0xb9, mFnAndThen);
      c.put({0x02, 0x00, 0x06});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mFnApply);
      c.put({0x02, 0x00});
      c.op2(0xb6, mIntUnbox);  // 8
      c.op2(0xba, idAdd1);
      c.put({0x00, 0x00});
      c.op2(0xba, idMul2);
      c.put({0x00, 0x00});
      c.op2(0xb9, mFnComp);
      c.put({0x02, 0x00, 0x06});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mFnApply);
      c.put({0x02, 0x00});
      c.op2(0xb6, mIntUnbox);  // 7
      c.put({0x60});
      c.op2(0xb8, mFnId);
      c.put({0x08});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mFnApply);
      c.put({0x02, 0x00});
      c.op2(0xb6, mIntUnbox);  // 5
      c.put({0x60});
      // even.and(gt5).test(8) == 1, Predicate.not(even).test(7) == 1, even.negate().test(4) == 0, isEqual(9).test(9) == 1
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xba, idGt5);
      c.put({0x00, 0x00});
      c.op2(0xb9, mPrAnd);
      c.put({0x02, 0x00, 0x10, 8});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mPrTest);
      c.put({0x02, 0x00, 0x60});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb8, mPrNot);
      c.put({0x10, 7});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mPrTest);
      c.put({0x02, 0x00, 0x60});
      c.op2(0xba, idEven);
      c.put({0x00, 0x00});
      c.op2(0xb9, mPrNeg);
      c.put({0x01, 0x00, 0x07});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mPrTest);
      c.put({0x02, 0x00, 0x60});
      c.put({0x10, 9});
      c.op2(0xb8, mIntVal);
      c.op2(0xb8, mPrEq);
      c.put({0x10, 9});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mPrTest);
      c.put({0x02, 0x00, 0x60});
      // Consumer.andThen: acc twice with 6 -> acc[0] = 12
      c.put({0x04, 0xbc, 10, 0x4c, 0x2b});
      c.op2(0xba, idAcc);
      c.put({0x00, 0x00, 0x2b});
      c.op2(0xba, idAcc);
      c.put({0x00, 0x00});
      c.op2(0xb9, mCoAndThen);
      c.put({0x02, 0x00, 0x10, 6});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mCoAccept);
      c.put({0x02, 0x00, 0x2b, 0x03, 0x2e, 0x60});  // + 12
      // BinaryOperator.maxBy(naturalOrder()).apply(11, 22) == 22
      c.op2(0xb8, mCmpNat);
      c.op2(0xb8, mBoMaxBy);
      c.put({0x10, 11});
      c.op2(0xb8, mIntVal);
      c.put({0x10, 22});
      c.op2(0xb8, mIntVal);
      c.op2(0xb9, mBoApply);
      c.put({0x03, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 57});  // 8+7+5 + 1+1+0+1 + 12 + 22 = 57
      emitCondInc(c, 0, 0xa0, 1);

      // bit 2: CopyOnWriteArrayList snapshot iterator + ConcurrentLinkedQueue
      c.op2(0xbb, cCow);
      c.put({0x59});
      c.op2(0xb7, mCowInit);
      c.put({0x4c, 0x2b, 0x10, 10});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mCowAdd);
      c.put({0x57, 0x2b, 0x10, 20});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mCowAddAbs);
      c.put({0x57, 0x2b, 0x10, 10});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mCowAddAbs);  // false (0)
      c.put({0x57, 0x2b});
      c.op2(0xb6, mCowItr);
      c.put({0x4d});  // loc2 = snapshot iterator of [10, 20]
      c.put({0x2b, 0x10, 99});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mCowAdd);  // mutates list after iterator created!
      c.put({0x57, 0x03, 0x3e});
      size_t lpCow = c.b.size();
      c.put({0x2c});
      c.op2(0xb9, mItrHas);
      c.put({0x01, 0x00});
      size_t brCow = c.br(0x99);
      c.put({0x1d, 0x2c});
      c.op2(0xb9, mItrNext);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x3e});
      c.patchBr(c.br(0xa7), lpCow);
      c.patchBr(brCow, c.b.size());
      // ConcurrentLinkedQueue offer 5, 7 -> poll -> 5
      c.op2(0xbb, cClq);
      c.put({0x59});
      c.op2(0xb7, mClqInit);
      c.put({0x4c, 0x2b, 0x08});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mClqOffer);
      c.put({0x57, 0x2b, 0x10, 7});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mClqOffer);
      c.put({0x57, 0x1d, 0x2b});
      c.op2(0xb6, mClqPoll);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 35});  // (10+20) + 5 = 35
      emitCondInc(c, 0, 0xa0, 2);

      // bit 4: ReentrantReadWriteLock reentrant read + write lock hold counts
      c.op2(0xbb, cRwl);
      c.put({0x59});
      c.op2(0xb7, mRwlInit);
      c.put({0x4c, 0x2b});
      c.op2(0xb6, mRwlR);
      c.put({0x59});
      c.op2(0xb9, mLkLock);
      c.put({0x01, 0x00});
      c.op2(0xb9, mLkLock);
      c.put({0x01, 0x00, 0x2b});
      c.op2(0xb6, mRwlRcnt);  // 2
      c.put({0x2b});
      c.op2(0xb6, mRwlR);
      c.put({0x59});
      c.op2(0xb9, mLkUnlock);
      c.put({0x01, 0x00});
      c.op2(0xb9, mLkUnlock);
      c.put({0x01, 0x00, 0x2b});
      c.op2(0xb6, mRwlW);
      c.put({0x59});
      c.op2(0xb9, mLkLock);
      c.put({0x01, 0x00});
      c.op2(0xb9, mLkLock);
      c.put({0x01, 0x00, 0x2b});
      c.op2(0xb6, mRwlWcnt);  // 2
      c.put({0x60, 0x2b});
      c.op2(0xb6, mRwlW);
      c.put({0x59});
      c.op2(0xb9, mLkUnlock);
      c.put({0x01, 0x00});
      c.op2(0xb9, mLkUnlock);
      c.put({0x01, 0x00, 0x07});  // 2 + 2 = 4
      emitCondInc(c, 0, 0xa0, 4);

      // bit 8: CyclicBarrier(3, action) + LongAdder across 3 threads (2 spawned + main)
      c.op2(0xbb, cLa);
      c.put({0x59});
      c.op2(0xb7, mLaInit);
      c.put({0x4c});  // loc1 = la
      c.op2(0xbb, cCb);
      c.put({0x59, 0x06, 0x2b});
      c.op2(0xba, idBarAct);
      c.put({0x00, 0x00});
      c.op2(0xb7, mCbInit);
      c.put({0x4d});  // loc2 = cb
      // Spawn 2 threads
      c.op2(0xbb, cThr);
      c.put({0x59, 0x2c, 0x2b});
      c.op2(0xba, idBarTask);
      c.put({0x00, 0x00});
      c.op2(0xb7, mThrInit);
      c.put({0x4e, 0x2d});
      c.op2(0xb6, mThrStart);
      c.op2(0xbb, cThr);
      c.put({0x59, 0x2c, 0x2b});
      c.op2(0xba, idBarTask);
      c.put({0x00, 0x00});
      c.op2(0xb7, mThrInit);
      c.put({0x3a, 4, 0x19, 4});
      c.op2(0xb6, mThrStart);
      // Main thread also increments & awaits barrier
      c.put({0x2b});
      c.op2(0xb6, mLaInc);
      c.put({0x2c});
      c.op2(0xb6, mCbAwait);
      c.put({0x57, 0x2d});
      c.op2(0xb6, mThrJoin);
      c.put({0x19, 4});
      c.op2(0xb6, mThrJoin);
      c.put({0x2b});
      c.op2(0xb6, mLaSum);
      c.put({0x88, 0x10, 103});  // 3 increments + 100 barrierAction = 103
      emitCondInc(c, 0, 0xa0, 8);

      // bit 16: DoubleAdder + AtomicIntegerArray + AtomicLongArray + AtomicReferenceArray
      c.op2(0xbb, cDa);
      c.put({0x59});
      c.op2(0xb7, mDaInit);
      c.put({0x59});
      c.op2(0x14, dTwoHalf);
      c.op2(0xb6, mDaAdd);
      c.put({0x59});
      c.op2(0x14, dOneHalf);
      c.op2(0xb6, mDaAdd);
      c.op2(0xb6, mDaSum);
      c.put({0x8e});  // 4
      c.op2(0xbb, cAia);
      c.put({0x59, 0x05});
      c.op2(0xb7, mAiaInit);
      c.put({0x59, 0x03, 0x10, 10});
      c.op2(0xb6, mAiaAdd);  // 10
      c.put({0x5f, 0x03, 0x10, 10, 0x10, 25});
      c.op2(0xb6, mAiaCas);  // 1
      c.put({0x60, 0x60});
      c.op2(0xbb, cAla);
      c.put({0x59, 0x05});
      c.op2(0xb7, mAlaInit);
      c.put({0x04, 0x10, 12, 0x85});
      c.op2(0xb6, mAlaAdd);
      c.put({0x88, 0x60});  // +12
      c.op2(0xbb, cAra);
      c.put({0x59, 0x05});
      c.op2(0xb7, mAraInit);
      c.put({0x59, 0x03, 0x10, 33});
      c.op2(0xb8, mIntVal);
      c.op2(0xb6, mAraSet);
      c.put({0x03});
      c.op2(0xb6, mAraGet);
      c.op2(0xb6, mIntUnbox);
      c.put({0x60, 0x10, 60});  // 4 + 10 + 1 + 12 + 33 = 60
      emitCondInc(c, 0, 0xa0, 16);

      // bit 32: ScheduledExecutorService.schedule(Callable, 5, MILLISECONDS).get() == 77
      c.put({0x05});
      c.op2(0xb8, mNewSched);
      c.put({0x4c, 0x2b});
      c.op2(0xba, idSchedCall);
      c.put({0x00, 0x00, 0x08, 0x85});
      c.op2(0xb2, fTuMs);
      c.op2(0xb9, mSchedCall);
      c.put({0x05, 0x00});
      c.op2(0xb9, mFutGet);
      c.put({0x01, 0x00});
      c.op2(0xb6, mIntUnbox);
      c.put({0x2b});
      c.op2(0xb9, mExecShut);
      c.put({0x01, 0x00, 0x10, 77});
      emitCondInc(c, 0, 0xa0, 32);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "testFuncAndConc", "()I", 10, 6, std::move(c.b));
    }
    auto bytes = cw.finish();
    if (!rt.loadBytes(bytes.data(), bytes.size()))
      return fprintf(stderr, "FAIL Core4FuncConcTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("Core4FuncConcTest");
    if (!runInterpAndJit(rt, tc, "testFuncAndConc", "()I", 63))
      return 1;
    gHeap.freeAll();
  }

  // C4-4: BufferedInputStream (mark/reset), SequenceInputStream, LineNumberReader,
  //       Files (createTempDirectory/createTempFile/readString/writeString/walk/mismatch),
  //       javax.crypto.Cipher (AES-256-GCM + tamper AEADBadTagException, AES-CBC-PKCS5, ChaCha20-Poly1305),
  //       KeyGenerator, KeyPairGenerator (Ed25519 + RSA) & Signature, Runtime.addShutdownHook, Class reflection.
  {
    mkdir("tmp", 0755);
    JvmRuntime rt;
    initRuntimeStreams(rt);
    // Helper classes for Class reflection: BaseReflect, SubReflect extends BaseReflect implements Runnable
    {
      ClassWriter bw("Core4RefBase", "java/lang/Object");
      bw.addField(0x0001, "pubBase", "I");
      bw.addField(0x0002, "privBase", "I");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, bw.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V"));
        c.put({0xb1});
        bw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      auto bb = bw.finish();
      if (!rt.loadBytes(bb.data(), bb.size()))
        return fprintf(stderr, "FAIL Core4RefBase load\n"), 1;
    }
    {
      ClassWriter sw("Core4RefSub", "Core4RefBase");
      sw.addInterface("java/lang/Runnable");
      sw.addField(0x0001, "pubSub", "I");
      sw.addField(0x0002, "privSub", "I");
      {
        ByteBuf c;
        c.put({0x2a});
        c.op2(0xb7, sw.addMember(CP_Methodref, "Core4RefBase", "<init>", "()V"));
        c.put({0xb1});
        sw.addMethod(0x0001, "<init>", "()V", 2, 1, std::move(c.b));
      }
      {
        ByteBuf c;
        c.put({0xb1});
        sw.addMethod(0x0001, "run", "()V", 1, 1, std::move(c.b));
      }
      auto sb = sw.finish();
      if (!rt.loadBytes(sb.data(), sb.size()))
        return fprintf(stderr, "FAIL Core4RefSub load\n"), 1;
    }

    ClassWriter cw("Core4IoCryptoTest", "java/lang/Object");
    uint16_t cBais = cw.addClass("java/io/ByteArrayInputStream"), cBis = cw.addClass("java/io/BufferedInputStream");
    uint16_t cSis = cw.addClass("java/io/SequenceInputStream"), cSr = cw.addClass("java/io/StringReader");
    uint16_t cLnr = cw.addClass("java/io/LineNumberReader");
    uint16_t cGcm = cw.addClass("javax/crypto/spec/GCMParameterSpec"), cIv = cw.addClass("javax/crypto/spec/IvParameterSpec");
    uint16_t cAead = cw.addClass("javax/crypto/AEADBadTagException"), cThr = cw.addClass("java/lang/Thread");
    uint16_t cBase = cw.addClass("Core4RefBase"), cSub = cw.addClass("Core4RefSub"), cRun = cw.addClass("java/lang/Runnable");
    uint16_t cMonth = cw.addClass("java/time/Month"), cCce = cw.addClass("java/lang/ClassCastException");

    uint16_t mStrBytes = cw.addMember(CP_Methodref, "java/lang/String", "getBytes", "()[B");
    uint16_t mStrEq = cw.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
    uint16_t mArrEq = cw.addMember(CP_Methodref, "java/util/Arrays", "equals", "([B[B)Z");
    uint16_t mBaisInit = cw.addMember(CP_Methodref, "java/io/ByteArrayInputStream", "<init>", "([B)V");
    uint16_t mBisInit = cw.addMember(CP_Methodref, "java/io/BufferedInputStream", "<init>", "(Ljava/io/InputStream;I)V");
    uint16_t mBisRead = cw.addMember(CP_Methodref, "java/io/BufferedInputStream", "read", "()I");
    uint16_t mBisMark = cw.addMember(CP_Methodref, "java/io/BufferedInputStream", "mark", "(I)V");
    uint16_t mBisReset = cw.addMember(CP_Methodref, "java/io/BufferedInputStream", "reset", "()V");
    uint16_t mSisInit = cw.addMember(CP_Methodref, "java/io/SequenceInputStream", "<init>", "(Ljava/io/InputStream;Ljava/io/InputStream;)V");
    uint16_t mSisAll = cw.addMember(CP_Methodref, "java/io/InputStream", "readAllBytes", "()[B");
    uint16_t mSrInit = cw.addMember(CP_Methodref, "java/io/StringReader", "<init>", "(Ljava/lang/String;)V");
    uint16_t mLnrInit = cw.addMember(CP_Methodref, "java/io/LineNumberReader", "<init>", "(Ljava/io/Reader;)V");
    uint16_t mLnrLine = cw.addMember(CP_Methodref, "java/io/LineNumberReader", "readLine", "()Ljava/lang/String;");
    uint16_t mLnrNum = cw.addMember(CP_Methodref, "java/io/LineNumberReader", "getLineNumber", "()I");

    // Files
    uint16_t mPathOf = cw.addMember(CP_Methodref, "java/nio/file/Path", "of", "(Ljava/lang/String;)Ljava/nio/file/Path;");
    uint16_t mPathRes = cw.addMember(CP_Methodref, "java/nio/file/Path", "resolve", "(Ljava/lang/String;)Ljava/nio/file/Path;");
    uint16_t mFilesMkTmpD = cw.addMember(CP_Methodref, "java/nio/file/Files", "createTempDirectory", "(Ljava/nio/file/Path;Ljava/lang/String;[Ljava/nio/file/attribute/FileAttribute;)Ljava/nio/file/Path;");
    uint16_t mFilesMkTmpF = cw.addMember(CP_Methodref, "java/nio/file/Files", "createTempFile", "(Ljava/nio/file/Path;Ljava/lang/String;Ljava/lang/String;[Ljava/nio/file/attribute/FileAttribute;)Ljava/nio/file/Path;");
    uint16_t mFilesWrS = cw.addMember(CP_Methodref, "java/nio/file/Files", "writeString", "(Ljava/nio/file/Path;Ljava/lang/CharSequence;)Ljava/nio/file/Path;");
    uint16_t mFilesRdS = cw.addMember(CP_Methodref, "java/nio/file/Files", "readString", "(Ljava/nio/file/Path;)Ljava/lang/String;");
    uint16_t mFilesWalk = cw.addMember(CP_Methodref, "java/nio/file/Files", "walk", "(Ljava/nio/file/Path;)Ljava/util/stream/Stream;");
    uint16_t mStreamCnt = cw.addMember(CP_InterfaceMethodref, "java/util/stream/Stream", "count", "()J");
    uint16_t mFilesMis = cw.addMember(CP_Methodref, "java/nio/file/Files", "mismatch", "(Ljava/nio/file/Path;Ljava/nio/file/Path;)J");
    uint16_t mFilesDel = cw.addMember(CP_Methodref, "java/nio/file/Files", "deleteIfExists", "(Ljava/nio/file/Path;)Z");

    // Crypto
    uint16_t mKgGet = cw.addMember(CP_Methodref, "javax/crypto/KeyGenerator", "getInstance", "(Ljava/lang/String;)Ljavax/crypto/KeyGenerator;");
    uint16_t mKgInit = cw.addMember(CP_Methodref, "javax/crypto/KeyGenerator", "init", "(I)V");
    uint16_t mKgGen = cw.addMember(CP_Methodref, "javax/crypto/KeyGenerator", "generateKey", "()Ljavax/crypto/SecretKey;");
    uint16_t mCipGet = cw.addMember(CP_Methodref, "javax/crypto/Cipher", "getInstance", "(Ljava/lang/String;)Ljavax/crypto/Cipher;");
    uint16_t mCipInit = cw.addMember(CP_Methodref, "javax/crypto/Cipher", "init", "(ILjava/security/Key;Ljava/security/spec/AlgorithmParameterSpec;)V");
    uint16_t mCipAad = cw.addMember(CP_Methodref, "javax/crypto/Cipher", "updateAAD", "([B)V");
    uint16_t mCipFin = cw.addMember(CP_Methodref, "javax/crypto/Cipher", "doFinal", "([B)[B");
    uint16_t mGcmInit = cw.addMember(CP_Methodref, "javax/crypto/spec/GCMParameterSpec", "<init>", "(I[B)V");
    uint16_t mIvInit = cw.addMember(CP_Methodref, "javax/crypto/spec/IvParameterSpec", "<init>", "([B)V");
    uint16_t mKpgGet = cw.addMember(CP_Methodref, "java/security/KeyPairGenerator", "getInstance", "(Ljava/lang/String;)Ljava/security/KeyPairGenerator;");
    uint16_t mKpgInit = cw.addMember(CP_Methodref, "java/security/KeyPairGenerator", "initialize", "(I)V");
    uint16_t mKpgGen = cw.addMember(CP_Methodref, "java/security/KeyPairGenerator", "generateKeyPair", "()Ljava/security/KeyPair;");
    uint16_t mKpPub = cw.addMember(CP_Methodref, "java/security/KeyPair", "getPublic", "()Ljava/security/PublicKey;");
    uint16_t mKpPriv = cw.addMember(CP_Methodref, "java/security/KeyPair", "getPrivate", "()Ljava/security/PrivateKey;");
    uint16_t mSigGet = cw.addMember(CP_Methodref, "java/security/Signature", "getInstance", "(Ljava/lang/String;)Ljava/security/Signature;");
    uint16_t mSigInitS = cw.addMember(CP_Methodref, "java/security/Signature", "initSign", "(Ljava/security/PrivateKey;)V");
    uint16_t mSigInitV = cw.addMember(CP_Methodref, "java/security/Signature", "initVerify", "(Ljava/security/PublicKey;)V");
    uint16_t mSigUpd = cw.addMember(CP_Methodref, "java/security/Signature", "update", "([B)V");
    uint16_t mSigSign = cw.addMember(CP_Methodref, "java/security/Signature", "sign", "()[B");
    uint16_t mSigVer = cw.addMember(CP_Methodref, "java/security/Signature", "verify", "([B)Z");

    // Runtime & Reflection
    uint16_t mRtGet = cw.addMember(CP_Methodref, "java/lang/Runtime", "getRuntime", "()Ljava/lang/Runtime;");
    uint16_t mRtAddH = cw.addMember(CP_Methodref, "java/lang/Runtime", "addShutdownHook", "(Ljava/lang/Thread;)V");
    uint16_t mRtRemH = cw.addMember(CP_Methodref, "java/lang/Runtime", "removeShutdownHook", "(Ljava/lang/Thread;)Z");
    uint16_t mThrInit = cw.addMember(CP_Methodref, "java/lang/Thread", "<init>", "()V");
    uint16_t mSubInit = cw.addMember(CP_Methodref, "Core4RefSub", "<init>", "()V");
    uint16_t mBaseInit = cw.addMember(CP_Methodref, "Core4RefBase", "<init>", "()V");
    uint16_t mClsAssign = cw.addMember(CP_Methodref, "java/lang/Class", "isAssignableFrom", "(Ljava/lang/Class;)Z");
    uint16_t mClsInst = cw.addMember(CP_Methodref, "java/lang/Class", "isInstance", "(Ljava/lang/Object;)Z");
    uint16_t mClsCast = cw.addMember(CP_Methodref, "java/lang/Class", "cast", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t mClsEnums = cw.addMember(CP_Methodref, "java/lang/Class", "getEnumConstants", "()[Ljava/lang/Object;");
    uint16_t mClsSup = cw.addMember(CP_Methodref, "java/lang/Class", "getSuperclass", "()Ljava/lang/Class;");
    uint16_t mClsIfs = cw.addMember(CP_Methodref, "java/lang/Class", "getInterfaces", "()[Ljava/lang/Class;");
    uint16_t mClsDflds = cw.addMember(CP_Methodref, "java/lang/Class", "getDeclaredFields", "()[Ljava/lang/reflect/Field;");
    uint16_t mClsFlds = cw.addMember(CP_Methodref, "java/lang/Class", "getFields", "()[Ljava/lang/reflect/Field;");
    uint16_t mClsDctors = cw.addMember(CP_Methodref, "java/lang/Class", "getDeclaredConstructors", "()[Ljava/lang/reflect/Constructor;");

    uint16_t sAbcd = cw.addString("ABCD"), sHi = cw.addString("hi"), sBye = cw.addString("bye"), sHibye = cw.addString("hibye");
    uint16_t sLines = cw.addString("one\r\ntwo\nthree");
    uint16_t sTmp = cw.addString("tmp"), sPref = cw.addString("c4walk_"), sFpref = cw.addString("f_"), sTxt = cw.addString(".txt");
    uint16_t sContent1 = cw.addString("abcd1234"), sContent2 = cw.addString("abcdX234"), sSubName = cw.addString("b.txt");
    uint16_t sAes = cw.addString("AES"), sAesGcm = cw.addString("AES/GCM/NoPadding"), sAesCbc = cw.addString("AES/CBC/PKCS5Padding");
    uint16_t sChaCha = cw.addString("ChaCha20-Poly1305"), sChaKey = cw.addString("ChaCha20");
    uint16_t sEd = cw.addString("Ed25519"), sRsa = cw.addString("RSA"), sShaRsa = cw.addString("SHA256withRSA");
    uint16_t sPlain = cw.addString("The quick brown fox jumps over the lazy dog!");
    uint16_t sAad = cw.addString("header-aad"), sIv12 = cw.addString("0123456789ab"), sIv16 = cw.addString("0123456789abcdef");

    {  // testIoAndFiles(): returns bitmask 0x07 (7)
      ByteBuf c;
      // loc0=score, loc1=dir, loc2=f1, loc3=f2
      c.put({0x03, 0x3b});
      // bit 1: BufferedInputStream mark/reset + SequenceInputStream + LineNumberReader
      c.op2(0xbb, cBis);
      c.put({0x59});
      c.op2(0xbb, cBais);
      c.put({0x59});
      c.op2(0x13, sAbcd);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mBaisInit);
      c.put({0x08});
      c.op2(0xb7, mBisInit);
      c.put({0x4c, 0x2b});
      c.op2(0xb6, mBisRead);  // 'A' (65)
      c.put({0x2b, 0x10, 10});
      c.op2(0xb6, mBisMark);
      c.put({0x2b});
      c.op2(0xb6, mBisRead);  // 'B' (66)
      c.put({0x2b});
      c.op2(0xb6, mBisReset);
      c.put({0x2b});
      c.op2(0xb6, mBisRead);  // 'B' (66) again!
      c.put({0x60, 0x60});    // 65 + 66 + 66 = 197
      c.op2(0xbb, cSis);
      c.put({0x59});
      c.op2(0xbb, cBais);
      c.put({0x59});
      c.op2(0x13, sHi);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mBaisInit);
      c.op2(0xbb, cBais);
      c.put({0x59});
      c.op2(0x13, sBye);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mBaisInit);
      c.op2(0xb7, mSisInit);
      c.op2(0xb6, mSisAll);
      c.op2(0x13, sHibye);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb8, mArrEq);  // 1
      c.put({0x60});
      c.op2(0xbb, cLnr);
      c.put({0x59});
      c.op2(0xbb, cSr);
      c.put({0x59});
      c.op2(0x13, sLines);
      c.op2(0xb7, mSrInit);
      c.op2(0xb7, mLnrInit);
      c.put({0x4c, 0x2b});
      c.op2(0xb6, mLnrLine);
      c.put({0x57, 0x2b});
      c.op2(0xb6, mLnrLine);
      c.put({0x57, 0x2b});
      c.op2(0xb6, mLnrNum);         // 2
      c.put({0x60, 0x11, 0, 200});  // 197 + 1 + 2 = 200
      emitCondInc(c, 0, 0xa0, 1);

      // bit 2: Files.createTempDirectory / createTempFile / writeString / readString / walk / mismatch
      c.op2(0x13, sTmp);
      c.op2(0xb8, mPathOf);
      c.op2(0x13, sPref);
      c.put({0x01});
      c.op2(0xb8, mFilesMkTmpD);
      c.put({0x4c});  // loc1 = dir
      c.put({0x2b});
      c.op2(0x13, sFpref);
      c.op2(0x13, sTxt);
      c.put({0x01});
      c.op2(0xb8, mFilesMkTmpF);
      c.put({0x4d});  // loc2 = f1
      c.put({0x2b});
      c.op2(0x13, sSubName);
      c.op2(0xb6, mPathRes);
      c.put({0x4e});  // loc3 = f2
      c.put({0x2c});
      c.op2(0x13, sContent1);
      c.op2(0xb8, mFilesWrS);
      c.put({0x57, 0x2d});
      c.op2(0x13, sContent1);
      c.op2(0xb8, mFilesWrS);
      c.put({0x57});
      // readString(f1).equals("abcd1234") (1) + mismatch(f1, f2)==-1 (1) + walk(dir).count()==3
      c.put({0x2c});
      c.op2(0xb8, mFilesRdS);
      c.op2(0x13, sContent1);
      c.op2(0xb6, mStrEq);
      c.put({0x2c, 0x2d});
      c.op2(0xb8, mFilesMis);
      c.put({0x88, 0x60});  // 1 + (-1) = 0
      c.put({0x2d});
      c.op2(0x13, sContent2);
      c.op2(0xb8, mFilesWrS);
      c.put({0x57, 0x2c, 0x2d});
      c.op2(0xb8, mFilesMis);
      c.put({0x88, 0x60});  // + 4
      c.put({0x2b});
      c.op2(0xb8, mFilesWalk);
      c.op2(0xb9, mStreamCnt);
      c.put({0x01, 0x00, 0x88, 0x60});  // + 3 = 7
      // Clean up temp files & dir
      c.put({0x2c});
      c.op2(0xb8, mFilesDel);
      c.put({0x57, 0x2d});
      c.op2(0xb8, mFilesDel);
      c.put({0x57, 0x2b});
      c.op2(0xb8, mFilesDel);
      c.put({0x57, 0x10, 7});
      emitCondInc(c, 0, 0xa0, 2);

      // bit 4: Runtime.addShutdownHook + removeShutdownHook
      c.op2(0xb8, mRtGet);
      c.put({0x4c});
      c.op2(0xbb, cThr);
      c.put({0x59});
      c.op2(0xb7, mThrInit);
      c.put({0x4d, 0x2b, 0x2c});
      c.op2(0xb6, mRtAddH);
      c.put({0x2b, 0x2c});
      c.op2(0xb6, mRtRemH);  // true (1)
      emitCondInc(c, 0, 0x99, 4);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "testIoAndFiles", "()I", 10, 5, std::move(c.b));
    }
    {  // testCryptoAndReflect(): returns bitmask 0x3F (63)
      ByteBuf c;
      std::vector<ClassWriter::RawEx> ex;
      // loc0=score, loc1=key/kp, loc2=cipher/sig, loc3=ct/sigBytes, loc4=pt, loc5=spec
      c.put({0x03, 0x3b});
      c.op2(0x13, sPlain);
      c.op2(0xb6, mStrBytes);
      c.put({0x3a, 4});  // loc4 = plaintext bytes

      // bit 1: AES-256-GCM round-trip + tamper throws AEADBadTagException
      c.op2(0x13, sAes);
      c.op2(0xb8, mKgGet);
      c.put({0x59, 0x11, 1, 0});  // init(256)
      c.op2(0xb6, mKgInit);
      c.op2(0xb6, mKgGen);
      c.put({0x4c});  // loc1 = AES-256 key
      c.op2(0xbb, cGcm);
      c.put({0x59, 0x11, 0, 128});
      c.op2(0x13, sIv12);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mGcmInit);
      c.put({0x3a, 5});  // loc5 = GCMParameterSpec
      c.op2(0x13, sAesGcm);
      c.op2(0xb8, mCipGet);
      c.put({0x4d, 0x2c, 0x04, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c});
      c.op2(0x13, sAad);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mCipAad);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mCipFin);
      c.put({0x4e});  // loc3 = ct
      // Decrypt
      c.put({0x2c, 0x05, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c});
      c.op2(0x13, sAad);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mCipAad);
      c.put({0x2c, 0x19, 3});
      c.op2(0xb6, mCipFin);
      c.put({0x19, 4});
      c.op2(0xb8, mArrEq);
      c.put({0x36, 6});  // loc6 = 1
      // Tamper ct[0] ^= 1 and decrypt -> must throw AEADBadTagException
      c.put({0x2d, 0x03, 0x2d, 0x03, 0x33, 0x04, 0x82, 0x54});
      uint16_t tGcm = (uint16_t)c.b.size();
      c.put({0x2c, 0x05, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c});
      c.op2(0x13, sAad);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mCipAad);
      c.put({0x2c, 0x19, 3});
      c.op2(0xb6, mCipFin);
      c.put({0x57, 0x03});
      size_t jGcm = c.br(0xa7);
      uint16_t eGcm = (uint16_t)c.b.size();
      uint16_t hGcm = (uint16_t)c.b.size();
      c.put({0x57, 0x04});
      c.patchBr(jGcm, c.b.size());
      ex.push_back({tGcm, eGcm, hGcm, cAead});
      c.put({0x15, 6, 0x60, 0x05});  // 1 + 1 = 2
      emitCondInc(c, 0, 0xa0, 1);

      // bit 2: AES-256-CBC/PKCS5Padding round-trip
      c.op2(0xbb, cIv);
      c.put({0x59});
      c.op2(0x13, sIv16);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mIvInit);
      c.put({0x3a, 5});
      c.op2(0x13, sAesCbc);
      c.op2(0xb8, mCipGet);
      c.put({0x4d, 0x2c, 0x04, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mCipFin);
      c.put({0x4e, 0x2c, 0x05, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c, 0x2d});
      c.op2(0xb6, mCipFin);
      c.put({0x19, 4});
      c.op2(0xb8, mArrEq);
      emitCondInc(c, 0, 0x99, 2);

      // bit 4: ChaCha20-Poly1305 round-trip
      c.op2(0x13, sChaKey);
      c.op2(0xb8, mKgGet);
      c.op2(0xb6, mKgGen);
      c.put({0x4c});
      c.op2(0xbb, cIv);
      c.put({0x59});
      c.op2(0x13, sIv12);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb7, mIvInit);
      c.put({0x3a, 5});
      c.op2(0x13, sChaCha);
      c.op2(0xb8, mCipGet);
      c.put({0x4d, 0x2c, 0x04, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mCipFin);
      c.put({0x4e, 0x2c, 0x05, 0x2b, 0x19, 5});
      c.op2(0xb6, mCipInit);
      c.put({0x2c, 0x2d});
      c.op2(0xb6, mCipFin);
      c.put({0x19, 4});
      c.op2(0xb8, mArrEq);
      emitCondInc(c, 0, 0x99, 4);

      // bit 8: Ed25519 KeyPairGenerator + Signature sign & verify (+ tampered verify == false)
      c.op2(0x13, sEd);
      c.op2(0xb8, mKpgGet);
      c.op2(0xb6, mKpgGen);
      c.put({0x4c});
      c.op2(0x13, sEd);
      c.op2(0xb8, mSigGet);
      c.put({0x4d, 0x2c, 0x2b});
      c.op2(0xb6, mKpPriv);
      c.op2(0xb6, mSigInitS);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mSigUpd);
      c.put({0x2c});
      c.op2(0xb6, mSigSign);
      c.put({0x4e, 0x2c, 0x2b});
      c.op2(0xb6, mKpPub);
      c.op2(0xb6, mSigInitV);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mSigUpd);
      c.put({0x2c, 0x2d});
      c.op2(0xb6, mSigVer);  // true (1)
      // Verify with wrong data -> false (0)
      c.put({0x2c, 0x2b});
      c.op2(0xb6, mKpPub);
      c.op2(0xb6, mSigInitV);
      c.put({0x2c});
      c.op2(0x13, sAad);
      c.op2(0xb6, mStrBytes);
      c.op2(0xb6, mSigUpd);
      c.put({0x2c, 0x2d});
      c.op2(0xb6, mSigVer);  // false (0)
      c.put({0x64, 0x04});   // 1 - 0 == 1
      emitCondInc(c, 0, 0xa0, 8);

      // bit 16: RSA (1024-bit) KeyPairGenerator + SHA256withRSA Signature sign & verify
      c.op2(0x13, sRsa);
      c.op2(0xb8, mKpgGet);
      c.put({0x59, 0x11, 4, 0});  // 1024 bits
      c.op2(0xb6, mKpgInit);
      c.op2(0xb6, mKpgGen);
      c.put({0x4c});
      c.op2(0x13, sShaRsa);
      c.op2(0xb8, mSigGet);
      c.put({0x4d, 0x2c, 0x2b});
      c.op2(0xb6, mKpPriv);
      c.op2(0xb6, mSigInitS);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mSigUpd);
      c.put({0x2c});
      c.op2(0xb6, mSigSign);
      c.put({0x4e, 0x2c, 0x2b});
      c.op2(0xb6, mKpPub);
      c.op2(0xb6, mSigInitV);
      c.put({0x2c, 0x19, 4});
      c.op2(0xb6, mSigUpd);
      c.put({0x2c, 0x2d});
      c.op2(0xb6, mSigVer);
      emitCondInc(c, 0, 0x99, 16);

      // bit 32: Class reflection (isAssignableFrom, isInstance, cast+CCE, getEnumConstants, getSuperclass, getInterfaces, getDeclaredFields vs getFields, getDeclaredConstructors)
      c.op2(0x13, cBase);
      c.op2(0x13, cSub);
      c.op2(0xb6, mClsAssign);  // 1
      c.op2(0x13, cRun);
      c.op2(0xbb, cSub);
      c.put({0x59});
      c.op2(0xb7, mSubInit);
      c.op2(0xb6, mClsInst);  // 1
      c.put({0x60});
      c.op2(0x13, cSub);
      c.op2(0xb6, mClsSup);
      c.op2(0x13, cBase);
      size_t okSup = c.br(0xa6);  // if_acmpne
      c.put({0x04, 0x60});
      c.patchBr(okSup, c.b.size());
      c.op2(0x13, cSub);
      c.op2(0xb6, mClsIfs);
      c.put({0xbe, 0x60});  // +1 (Runnable)
      c.op2(0x13, cSub);
      c.op2(0xb6, mClsDflds);
      c.put({0xbe, 0x60});  // +2 (pubSub, privSub)
      c.op2(0x13, cSub);
      c.op2(0xb6, mClsFlds);
      c.put({0xbe, 0x60});  // +2 (pubSub, pubBase)
      c.op2(0x13, cSub);
      c.op2(0xb6, mClsDctors);
      c.put({0xbe, 0x60});  // +1
      c.op2(0x13, cMonth);
      c.op2(0xb6, mClsEnums);
      c.put({0xbe, 0x60, 0x36, 6});  // loc6 = 21
      // Sub.class.cast(new Base()) throws ClassCastException -> +1
      uint16_t tCce = (uint16_t)c.b.size();
      c.op2(0x13, cSub);
      c.op2(0xbb, cBase);
      c.put({0x59});
      c.op2(0xb7, mBaseInit);
      c.op2(0xb6, mClsCast);
      c.put({0x57, 0x03});
      size_t jCce = c.br(0xa7);
      uint16_t eCce = (uint16_t)c.b.size();
      uint16_t hCce = (uint16_t)c.b.size();
      c.put({0x57, 0x04});
      c.patchBr(jCce, c.b.size());
      ex.push_back({tCce, eCce, hCce, cCce});
      c.put({0x15, 6, 0x60, 0x10, 22});  // 1+1+1+1+2+2+1+12+1 = 22
      emitCondInc(c, 0, 0xa0, 32);

      c.put({0x1a, 0xac});
      cw.addMethod(0x0009, "testCryptoAndReflect", "()I", 10, 7, std::move(c.b), std::move(ex));
    }
    auto bytes = cw.finish();
    if (!rt.loadBytes(bytes.data(), bytes.size()))
      return fprintf(stderr, "FAIL Core4IoCryptoTest load\n"), 1;
    JvmJit jit;
    if (!jit.compile(rt, verifyIr, dumpIr))
      return 1;
    JClass* tc = rt.findClass("Core4IoCryptoTest");
    if (!runInterpAndJit(rt, tc, "testIoAndFiles", "()I", 7))
      return 1;
    if (!runInterpAndJit(rt, tc, "testCryptoAndReflect", "()I", 63))
      return 1;
    gHeap.freeAll();
  }

  return 0;
}

__attribute__((noinline, cold)) static int runSelfTest(bool bench, bool verifyIr, bool dumpIr) {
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
    if (runModernJavaFeatureTests(verifyIr, dumpIr) != 0)
      return 1;
    printf("MODERN JAVA TESTS PASSED (streams/collectors, concurrent/executors/CompletableFuture, NIO/ByteBuffer, java.time, BigDecimal/collections/GZIP, record/switch/defaults/String11+/suppressed/annotations)\n");
    if (runRound2StdlibFeatureTests(verifyIr, dumpIr) != 0)
      return 1;
    printf("ROUND 2 STDLIB TESTS PASSED (crypto/HMAC/HexFormat/UUID, java.net/URI/URL/sockets, ProcessBuilder/Runtime, DataIO/RAF/ZIP/FileChannel/views, Dynamic Proxy, ThreadLocal/WeakRef/GC, Properties/ServiceLoader/Format/Collections)\n");
    if (runCore3Tests(verifyIr, dumpIr) != 0)
      return 1;
    printf("CORE 3 TESTS PASSED (Dynamic Lazy JIT, Object.clone/Cloneable, JVM exception checks, MethodHandles/VarHandle atomics, ClassLoader/Reflection/Array/Modifier, ObjectSerialization cycles, NIO Selector/Pipe, HttpClient/HttpURLConnection, Comparator combinators, Regex flags/quote/named groups/append, Logger/StringBuffer/StrictMath/Date/Calendar/SimpleDateFormat/Charset)\n");
    if (runJvmGapOptTests(verifyIr, dumpIr) != 0)
      return 1;
    printf("GAP OPT TESTS PASSED (cached String.hashCode, inline String/StringBuilder/HashMap/HashSet, lazy builtins, coalesced BCE, direct Math/StrictMath, strided/bit-shift BCE, dom non-null, dyn small newarray, FP/8-arg callJitFn, try-block direct/inline)\n");
    if (runJvmCore4Tests(verifyIr, dumpIr) != 0)
      return 1;
    printf("CORE 4 TESTS PASSED (TreeMap/NavigableMap, PriorityQueue, ArrayDeque/LinkedList/Stack/WeakHashMap GC, List/Set/Map.copyOf + Sequenced*, Optional*/StringJoiner/Objects, Math.*Exact/Integer/Long/Character, java.time Zoned/Offset/Clock/ChronoUnit, Function/Predicate combinators, COWList/CLQ/RWLock/CyclicBarrier/LongAdder/Atomic*Array/ScheduledExec, Buffered/Sequence/LineNumber IO, Files.walk/mismatch, OpenSSL Cipher AES-GCM/CBC/ChaCha20 + Ed25519/RSA Signature, Runtime.addShutdownHook, Class reflection)\n");
  }
  return 0;
}
