//! How the declarations of an IR are reached from what exists at runtime
//! (IR.md §4).
//!
//! A value crosses as a type where a signature, a property or a parent
//! names it: [`VALUE`]. `keyof M` and the `M` of `M[K]` name a map, and
//! no value of it crosses: [`KEYED`]. An index reads the map's
//! properties, so their types are values where it is one: [`PROPS`]. An
//! alias is the type it stands for, reached as it is.
//!
//! A type argument is reached as its parameter is named: the `M` of
//! `EventTarget<M>` only as a map where `EventTarget` only indexes it.
//! One no member names is a value.

use std::collections::HashMap;

use crate::ir::*;
use crate::resolve::{Context, Location, Symbols, Target, TypeDecl};

/// A value of the type crosses.
pub const VALUE: u8 = 1;
/// It is the map of a `keyof` or of an index.
pub const KEYED: u8 = 2;
/// It is the map of an index: its properties' types are values.
pub const PROPS: u8 = 4;

const BITS: [u8; 3] = [VALUE, KEYED, PROPS];

/// What the walk starts from.
#[derive(Clone, Copy, Debug)]
pub enum Roots<'r> {
    /// What exists at runtime (§4): the functions, variables and
    /// constants of the top level, of a namespace and of a `module`
    /// block, each class, and each interface or enum with a static or a
    /// constructor that runs a JS value. With them the declarations
    /// `named`, and then what none of those reach, which is kept whole.
    /// `erased` is what the IR's types state less than their source of.
    Real {
        named: &'r [Location],
        erased: &'r [Erased],
    },
    /// Every declaration but a `type interface`, as the IR states them:
    /// what a valid IR's `type interface`s are reached from.
    Stated,
}

/// A value's type that a producer read as less than it was written, by
/// what it named: a value edge the IR's own types no longer state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Erased {
    /// The declaration the type was written in. It is followed as that
    /// declaration is reached; with none, it was a function's, a
    /// variable's or a constant's, which exist at runtime. One the IR
    /// doesn't have is as one nothing reaches: what it named is kept
    /// whole.
    pub owner: Option<Location>,
    /// How the owner is reached for it to be followed: [`VALUE`] for a
    /// member, with [`PROPS`] for a property, and each bit for a parent.
    pub when: u8,
    /// What it was named as: [`VALUE`], or the map of a `keyof`
    /// ([`KEYED`]) and of an index (with [`PROPS`]) that was read as less.
    /// A map is no more reached for it, as the IR states no key of it:
    /// the properties an index read are values.
    pub how: u8,
    pub names: ErasedName,
}

/// What an [`Erased`] type named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErasedName {
    Decl(Location),
    /// A type parameter of the owner.
    Param(String),
    /// A type as the owner writes it, named as a value's is: each of its
    /// arguments as what it is given to names its parameter.
    Type(Type),
}

/// How each declaration is reached.
#[derive(Clone, Debug, Default)]
pub struct Reach {
    sites: HashMap<(Option<usize>, Location), Reached>,
}

#[derive(Clone, Debug, Default)]
struct Reached {
    bits: u8,
    interface: bool,
    heir: bool,
    /// What first reached it as each of [`VALUE`], [`KEYED`] and
    /// [`PROPS`].
    via: [Option<String>; 3],
}

impl Reach {
    /// How the IR's declaration at `loc` is reached: [`VALUE`], [`KEYED`]
    /// and [`PROPS`], or `0` by nothing.
    pub fn bits(&self, loc: &Location) -> u8 {
        self.bits_in(None, loc)
    }

    /// [`Reach::bits`], of a declaration of the lib `lib`.
    pub fn bits_in(&self, lib: Option<usize>, loc: &Location) -> u8 {
        let site = self.sites.get(&(lib, loc.clone()));
        site.map_or(0, |s| s.bits)
    }

    /// Whether the IR's declaration at `loc` is an interface reached as a
    /// map alone: no value of it crosses.
    pub fn type_level(&self, loc: &Location) -> bool {
        let site = self.sites.get(&(None, loc.clone()));
        site.is_some_and(|s| s.interface && s.bits != 0 && s.bits & VALUE == 0)
    }

    /// Whether the IR's interface at `loc` is a map for what it extends
    /// alone: nothing reaches it, and a parent of it is a lib's `type
    /// interface`.
    pub fn heir(&self, loc: &Location) -> bool {
        let site = self.sites.get(&(None, loc.clone()));
        site.is_some_and(|s| s.heir)
    }

    /// The interfaces of the IR that are [`Reach::type_level`], in order
    /// of location.
    pub fn type_level_all(&self) -> Vec<&Location> {
        let own = self.sites.keys().filter(|(lib, _)| lib.is_none());
        let mut out: Vec<&Location> = own
            .map(|(_, loc)| loc)
            .filter(|loc| self.type_level(loc))
            .collect();
        out.sort_by_key(|l| (&l.module, &l.path));
        out
    }

    /// What first reached the declaration at `loc` of `lib` as `bit`.
    pub fn via(&self, lib: Option<usize>, loc: &Location, bit: u8) -> Option<&str> {
        let site = self.sites.get(&(lib, loc.clone()))?;
        let at = BITS.iter().position(|b| *b == bit)?;
        site.via[at].as_deref()
    }
}

struct Site<'a> {
    lib: Option<usize>,
    loc: Location,
    decl: TypeDecl<'a>,
    bits: u8,
    via: [Option<String>; 3],
    /// How it names each of its type parameters, reached as each bit.
    usage: [Vec<u8>; 3],
    /// What its erased types named, each with how it is reached for that.
    erased: Vec<(u8, u8, ErasedName)>,
    /// Whether nothing reaches it and it extends a lib's `type interface`.
    heir: bool,
}

impl Site<'_> {
    fn tparams(&self) -> usize {
        match self.decl {
            TypeDecl::Class(c) => c.tparams.len(),
            TypeDecl::Alias(a) => a.tparams.len(),
            TypeDecl::Enum(_) => 0,
        }
    }

    fn interface(&self) -> bool {
        matches!(self.decl, TypeDecl::Class(c) if c.kind == ClassKind::Interface)
    }

    fn label(&self) -> String {
        format!("`{}`", self.loc.path.join("."))
    }
}

/// A function, variable or constant of the IR, where it is declared.
struct Value<'a> {
    module: Option<&'a str>,
    ns: Vec<&'a str>,
    member: &'a Member,
}

struct Walk<'s, 'a> {
    sym: &'s Symbols<'a>,
    sites: Vec<Site<'a>>,
    index: HashMap<(Option<usize>, Location), usize>,
    /// The type parameters in scope, innermost last, each with how it is
    /// named so far.
    scope: Vec<(&'a str, u8)>,
    /// Whether a type parameter of a signature that nothing names has
    /// its bound and default reached as a value's: not while
    /// [`Walk::usages`] finds which are named.
    unnamed_are_values: bool,
    /// The declarations named since the last [`Walk::take`].
    hits: Vec<(usize, u8)>,
    /// The bits a declaration is reached as that aren't followed yet.
    pending: Vec<(usize, u8)>,
}

/// How `ir`, which resolves against `libs` (`with`, §5), is reached from
/// `roots`.
pub fn reach(ir: &Ir, libs: &[&Ir], roots: Roots<'_>) -> Reach {
    let sym = Symbols::with_libs(ir, libs);
    let mut walk = Walk {
        sym: &sym,
        sites: Vec::new(),
        index: HashMap::new(),
        scope: Vec::new(),
        unnamed_are_values: true,
        hits: Vec::new(),
        pending: Vec::new(),
    };
    let mut values = Vec::new();
    walk.collect(&ir.items, None, None, &mut Vec::new(), &mut values);
    for (i, lib) in libs.iter().enumerate() {
        walk.collect(&lib.items, Some(i), None, &mut Vec::new(), &mut Vec::new());
    }
    // What a type of no declaration named, and of one the IR doesn't
    // have, which nothing reaches.
    let (mut real, mut unreached) = (Vec::new(), Vec::new());
    let mut unreached_types = Vec::new();
    if let Roots::Real { erased, .. } = roots {
        for e in erased {
            let owner = e
                .owner
                .as_ref()
                .map(|loc| walk.index.get(&(None, loc.clone())));
            match (owner, &e.names) {
                (Some(Some(&i)), names) => {
                    walk.sites[i].erased.push((e.when, e.how, names.clone()))
                }
                (owner, ErasedName::Decl(loc)) => {
                    let named = walk.index.get(&(None, loc.clone()));
                    let of = if owner.is_none() {
                        &mut real
                    } else {
                        &mut unreached
                    };
                    of.extend(named.map(|i| (*i, e.how)));
                }
                (Some(None), ErasedName::Type(t)) => {
                    unreached_types.extend(e.owner.as_ref().map(|at| (at, t)));
                }
                _ => {}
            }
        }
    }
    walk.usages();

    for v in &values {
        let cx = Context {
            module: v.module,
            namespace: v.ns.clone(),
            ..Context::default()
        };
        walk.member(v.member, &cx);
        let name = v.member.kind.name().unwrap_or("new");
        let from = v.ns.iter().copied().chain([name]).collect::<Vec<_>>();
        walk.take(&format!("`{}`", from.join(".")));
    }
    let own = |s: &Site<'_>| s.lib.is_none();
    for i in 0..walk.sites.len() {
        let site = &walk.sites[i];
        let root = match roots {
            Roots::Real { named, .. } => named.contains(&site.loc) || has_value(site.decl),
            Roots::Stated => match site.decl {
                TypeDecl::Class(c) => !c.type_level,
                TypeDecl::Enum(_) => true,
                TypeDecl::Alias(_) => false,
            },
        };
        if own(site) && root {
            walk.hits.push((i, VALUE));
        }
    }
    walk.take("its own JS value");
    for (i, how) in real {
        walk.erased_as(i, how);
    }
    walk.take("a type the IR doesn't state");
    walk.close();
    if let Roots::Real { .. } = roots {
        // What nothing real reaches is kept as it is declared, and what it
        // names with it.
        for i in 0..walk.sites.len() {
            let site = &walk.sites[i];
            let kept = match site.decl {
                TypeDecl::Class(c) if c.kind == ClassKind::Interface => site.bits == 0,
                TypeDecl::Alias(_) => site.bits == 0,
                _ => site.bits & VALUE == 0,
            };
            if own(site) && kept {
                // A lib binds nothing of its map, so what extends one is
                // no value either.
                let whole = !walk.heir(i, &mut Vec::new());
                walk.sites[i].heir = !whole;
                walk.hits
                    .push((i, if whole { VALUE } else { KEYED | PROPS }));
            }
        }
        for (i, how) in unreached {
            walk.erased_as(i, how);
        }
        for (at, t) in unreached_types {
            walk.ty(t, VALUE, &at.context());
        }
        walk.take("no declaration: it is kept whole");
        walk.close();
    }

    let sites = walk.sites.into_iter().map(|s| {
        let reached = Reached {
            bits: s.bits,
            interface: s.interface(),
            heir: s.heir,
            via: s.via,
        };
        ((s.lib, s.loc), reached)
    });
    Reach {
        sites: sites.collect(),
    }
}

/// Whether something of `decl` binds through a JS value of its own: a
/// class, and an interface or enum with a static or with a constructor
/// that is more than an object literal's.
fn has_value(decl: TypeDecl<'_>) -> bool {
    let through = |m: &Member| {
        m.is_static || matches!(m.kind, MemberKind::New(_)) && m.meta.attrs.js.object().is_none()
    };
    match decl {
        TypeDecl::Class(c) => c.kind == ClassKind::Class || c.members.iter().any(through),
        TypeDecl::Enum(e) => e.members.iter().any(through),
        TypeDecl::Alias(_) => false,
    }
}

impl<'a> Walk<'_, 'a> {
    /// Whether the interface `i`, which nothing reaches, extends a lib's
    /// `type interface`, through interfaces nothing reaches either.
    fn heir(&self, i: usize, seen: &mut Vec<usize>) -> bool {
        let site = &self.sites[i];
        let TypeDecl::Class(c) = site.decl else {
            return false;
        };
        if seen.contains(&i) || !site.interface() {
            return false;
        }
        seen.push(i);
        let cx = Context {
            lib: site.lib,
            ..site.loc.context()
        };
        let cx = cx.with_class(c);
        c.extends.iter().any(|parent| {
            let Some(Target::Decl(loc, _)) = self.sym.resolve(&parent.path, &cx) else {
                return false;
            };
            let lib = self.sym.lib_of(&parent.path, &cx);
            let Some(&p) = self.index.get(&(lib, loc.clone())) else {
                return false;
            };
            match self.sites[p].decl {
                TypeDecl::Class(parent) if lib.is_some() => parent.type_level,
                _ => self.sites[p].bits == 0 && self.heir(p, seen),
            }
        })
    }

    fn collect(
        &mut self,
        items: &'a [Decl],
        lib: Option<usize>,
        module: Option<&'a str>,
        ns: &mut Vec<&'a str>,
        values: &mut Vec<Value<'a>>,
    ) {
        for d in items {
            let (name, decl) = match d {
                Decl::Namespace(n) => {
                    ns.push(&n.name);
                    self.collect(&n.items, lib, module, ns, values);
                    ns.pop();
                    continue;
                }
                Decl::Module(m) => {
                    self.collect(&m.items, lib, Some(&m.spec), &mut Vec::new(), values);
                    continue;
                }
                Decl::Member(member) => {
                    values.push(Value {
                        module,
                        ns: ns.clone(),
                        member,
                    });
                    continue;
                }
                Decl::Class(c) => (&c.name, TypeDecl::Class(c)),
                Decl::Enum(e) => (&e.name, TypeDecl::Enum(e)),
                Decl::Alias(a) => (&a.name, TypeDecl::Alias(a)),
            };
            let loc = Location {
                module: module.map(Into::into),
                path: ns
                    .iter()
                    .copied()
                    .chain([name.as_str()])
                    .map(Into::into)
                    .collect(),
            };
            if self.index.contains_key(&(lib, loc.clone())) {
                continue;
            }
            self.index.insert((lib, loc.clone()), self.sites.len());
            let mut site = Site {
                lib,
                loc,
                decl,
                bits: 0,
                via: Default::default(),
                usage: Default::default(),
                erased: Vec::new(),
                heir: false,
            };
            site.usage = [0; 3].map(|_: u8| vec![0; site.tparams()]);
            self.sites.push(site);
        }
    }

    /// How each generic declaration names its type parameters: the least
    /// that holds of every declaration at once, one's being through those
    /// of the declarations it names. A parameter that nothing names at
    /// that point, round whatever cycle passes it on, is a value: a member
    /// the IR doesn't state may be typed by it. What that names in turn
    /// is then added, and only ever added, so the order the declarations
    /// are in decides nothing.
    fn usages(&mut self) {
        let generic: Vec<usize> = (0..self.sites.len())
            .filter(|i| self.sites[*i].tparams() > 0)
            .collect();
        self.unnamed_are_values = false;
        self.settle(&generic);
        for &i in &generic {
            for named in &mut self.sites[i].usage[0] {
                if *named == 0 {
                    *named = VALUE;
                }
            }
        }
        self.unnamed_are_values = true;
        self.settle(&generic);
    }

    fn settle(&mut self, generic: &[usize]) {
        loop {
            let mut changed = false;
            for &i in generic {
                for (b, bit) in BITS.into_iter().enumerate() {
                    let used = self.expand(i, bit);
                    self.hits.clear();
                    for (named, used) in self.sites[i].usage[b].iter_mut().zip(used) {
                        changed |= *named | used != *named;
                        *named |= used;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Reaches each declaration named since the last one as it was named,
    /// from `from`.
    fn take(&mut self, from: &str) {
        for (i, mode) in std::mem::take(&mut self.hits) {
            let site = &mut self.sites[i];
            let new = mode & !site.bits;
            if new == 0 {
                continue;
            }
            site.bits |= new;
            for (b, bit) in BITS.into_iter().enumerate() {
                if new & bit != 0 {
                    site.via[b] = Some(from.to_string());
                    self.pending.push((i, bit));
                }
            }
        }
    }

    /// Follows what each declaration reached names, until nothing is
    /// added. A lib's class or enum reached as a value isn't followed: the
    /// lib states what it names (§5).
    fn close(&mut self) {
        while let Some((i, bit)) = self.pending.pop() {
            let site = &self.sites[i];
            let alias = matches!(site.decl, TypeDecl::Alias(_));
            if site.lib.is_some() && bit == VALUE && !alias {
                continue;
            }
            let from = site.label();
            self.expand(i, bit);
            self.take(&from);
        }
    }

    /// Names what the declaration `i` does where it is reached as `bit`,
    /// and returns how that names each of its type parameters.
    fn expand(&mut self, i: usize, bit: u8) -> Vec<u8> {
        let (lib, loc, decl) = {
            let site = &self.sites[i];
            (site.lib, site.loc.clone(), site.decl)
        };
        let base = Context {
            lib,
            ..loc.context()
        };
        match decl {
            TypeDecl::Alias(a) => {
                let cx = base.with_tparams(&a.tparams);
                self.enter(&a.tparams);
                self.ty(&a.ty, bit, &cx);
                let erased = self.erased(i, bit, &cx);
                self.leave(&a.tparams, &cx, bit == VALUE, &erased)
            }
            TypeDecl::Class(c) => {
                let cx = base.with_class(c);
                self.enter(&c.tparams);
                let parents = c.extends.iter().chain(&c.implements);
                match bit {
                    VALUE => {
                        parents.for_each(|p| self.named(p, VALUE, &cx));
                        for (element, t) in c.assoc.iter().flat_map(|a| &a.rows) {
                            self.ty(element, VALUE, &cx);
                            self.ty(t, VALUE, &cx);
                        }
                        for m in &c.members {
                            self.member(m, &cx);
                        }
                    }
                    KEYED => parents.for_each(|p| self.named(p, KEYED, &cx)),
                    _ => {
                        parents.for_each(|p| self.named(p, PROPS, &cx));
                        for m in c.members.iter().filter(|m| is_property(m)) {
                            self.ty(&m.result, VALUE, &cx);
                        }
                    }
                }
                let erased = self.erased(i, bit, &cx);
                self.leave(&c.tparams, &cx, bit == VALUE, &erased)
            }
            TypeDecl::Enum(e) => {
                if bit == VALUE {
                    for parent in &e.extends {
                        self.path(parent, VALUE, &base);
                    }
                    for arm in &e.arms {
                        arm.payload.iter().for_each(|t| self.ty(t, VALUE, &base));
                        let preds = arm.meta.attrs.js.instance().unwrap_or_default();
                        for of in preds.iter().filter_map(|p| p.of.as_ref()) {
                            self.path(of, VALUE, &base);
                        }
                    }
                    for m in &e.members {
                        self.member(m, &base);
                    }
                }
                self.erased(i, bit, &base);
                Vec::new()
            }
        }
    }

    /// Names what the types of the declaration `i` that the IR doesn't
    /// state did, where it is reached as `bit`, and returns how each
    /// names a type parameter of the declaration: none is marked as one
    /// the IR names, which [`Walk::leave`] is to find first.
    fn erased(&mut self, i: usize, bit: u8, cx: &Context<'_>) -> Vec<(String, u8)> {
        let (mut params, mut decls, mut types) = (Vec::new(), Vec::new(), Vec::new());
        for (when, how, names) in &self.sites[i].erased {
            if when & bit == 0 {
                continue;
            }
            match names {
                ErasedName::Decl(loc) => {
                    let named = self.index.get(&(None, loc.clone()));
                    decls.extend(named.map(|j| (*j, *how)));
                }
                ErasedName::Param(name) => params.push((name.clone(), *how)),
                ErasedName::Type(t) => types.push(t.clone()),
            }
        }
        for (j, how) in decls {
            self.erased_as(j, how);
        }
        let stated: Vec<u8> = self.scope.iter().map(|p| p.1).collect();
        for t in types {
            self.ty(&t, VALUE, cx);
        }
        for (p, stated) in self.scope.iter_mut().zip(stated) {
            if p.1 != stated {
                params.push((p.0.to_string(), p.1 & !stated));
                p.1 = stated;
            }
        }
        params
    }

    /// Names the declaration `j` as a type the IR doesn't state did: a
    /// value, or a map whose properties an index read. A map is reached
    /// as one by what the IR states alone, so here its properties are
    /// values and it is as it was.
    fn erased_as(&mut self, j: usize, how: u8) {
        if how & VALUE != 0 {
            self.hits.push((j, VALUE));
        } else if how & PROPS != 0 {
            self.props_of(j, &mut Vec::new());
        }
    }

    /// Names what the properties of `j` hold as values, its own and its
    /// parents'.
    fn props_of(&mut self, j: usize, seen: &mut Vec<usize>) {
        if seen.contains(&j) {
            return;
        }
        seen.push(j);
        let site = &self.sites[j];
        let (lib, loc, decl) = (site.lib, site.loc.clone(), site.decl);
        let TypeDecl::Class(c) = decl else {
            self.hits.push((j, VALUE));
            return;
        };
        let base = Context {
            lib,
            ..loc.context()
        };
        let cx = base.with_class(c);
        self.enter(&c.tparams);
        for m in c.members.iter().filter(|m| is_property(m)) {
            self.ty(&m.result, VALUE, &cx);
        }
        self.leave(&c.tparams, &cx, false, &[]);
        for parent in c.extends.iter().chain(&c.implements) {
            let Some(Target::Decl(at, _)) = self.sym.resolve(&parent.path, &cx) else {
                continue;
            };
            let key = (self.sym.lib_of(&parent.path, &cx), at.clone());
            if let Some(&k) = self.index.get(&key) {
                self.props_of(k, seen);
            }
        }
    }

    fn enter(&mut self, ps: &'a [TypeParam]) {
        self.scope.extend(ps.iter().map(|p| (p.name.as_str(), 0)));
    }

    /// Names what the bounds and defaults of `ps` do, each as its
    /// parameter is named, and returns how each is. One that nothing
    /// names is a value where `value`, whatever `erased` names it as: how
    /// a type the IR doesn't state did, which only adds to what the IR
    /// says. The map of a `keyof` bound is a map however its key is named.
    fn leave(
        &mut self,
        ps: &'a [TypeParam],
        cx: &Context<'_>,
        value: bool,
        erased: &[(String, u8)],
    ) -> Vec<u8> {
        let start = self.scope.len() - ps.len();
        let mut followed = vec![0u8; ps.len()];
        // Not while the parameters the IR names are found.
        let erased = |p: &TypeParam| {
            let named = erased.iter().filter(|(name, _)| *name == p.name);
            named.fold(0, |all, (_, how)| all | how)
        };
        let erased: Vec<u8> = match self.unnamed_are_values {
            true => ps.iter().map(erased).collect(),
            false => vec![0; ps.len()],
        };
        loop {
            let mut more = false;
            for (i, p) in ps.iter().enumerate() {
                let named = match self.scope[start + i].1 {
                    0 if value && self.unnamed_are_values => VALUE,
                    named => named,
                };
                let named = named | erased[i];
                let new = named & !followed[i];
                if new == 0 {
                    continue;
                }
                followed[i] |= new;
                more = true;
                match &p.bound {
                    Some(Bound::Subtype(t)) => self.ty(t, new, cx),
                    Some(Bound::In(ts)) => ts.iter().for_each(|t| self.ty(t, new, cx)),
                    Some(Bound::KeyOf(_)) | None => {}
                }
                if let Some(d) = &p.default {
                    self.ty(d, new, cx);
                }
            }
            if !more {
                break;
            }
        }
        for p in ps {
            if let Some(Bound::KeyOf(map)) = &p.bound {
                self.ty(map, KEYED, cx);
            }
        }
        let named = self.scope.drain(start..).zip(erased);
        named.map(|((_, named), erased)| named | erased).collect()
    }

    /// Names what the signature of `m`, written in `cx`, does: every type
    /// of it is a value's.
    fn member(&mut self, m: &'a Member, cx: &Context<'_>) {
        let cx = cx.with_tparams(&m.tparams);
        self.enter(&m.tparams);
        for p in &m.params {
            self.ty(&p.ty, VALUE, &cx);
        }
        self.ty(&m.result, VALUE, &cx);
        if let Some(e) = &m.throws {
            self.path(e, VALUE, &cx);
        }
        self.leave(&m.tparams, &cx, true, &[]);
    }

    /// Names what `t`, written in `cx`, does where it is reached as
    /// `mode`. An empty and a union are what they hold, reached as they
    /// are; the element of a sequence, a tuple's and a future's value are
    /// values, and so are a function's parameters and result.
    fn ty(&mut self, t: &Type, mode: u8, cx: &Context<'_>) {
        match t {
            Type::Named(r) => self.named(r, mode, cx),
            Type::Index(map, key, top) => {
                self.ty(map, KEYED | PROPS, cx);
                self.ty(key, VALUE, cx);
                if let Some(top) = top {
                    self.ty(top, mode, cx);
                }
            }
            Type::Nullable(t, _) => self.ty(t, mode, cx),
            Type::Union(ts) => ts.iter().for_each(|t| self.ty(t, mode, cx)),
            Type::Vec(t)
            | Type::VecBox(t)
            | Type::Array(t)
            | Type::ArrBox(t)
            | Type::View { elem: t, .. } => self.ty(t, VALUE, cx),
            Type::Tuple(ts) | Type::TupleBox(ts) => ts.iter().for_each(|t| self.ty(t, VALUE, cx)),
            Type::Future(t, e) => {
                self.ty(t, VALUE, cx);
                self.path(e, VALUE, cx);
            }
            Type::Fn(f) => {
                f.params.iter().for_each(|t| self.ty(t, VALUE, cx));
                self.ty(&f.result, VALUE, cx);
                if let Some(e) = &f.throws {
                    self.path(e, VALUE, cx);
                }
            }
            _ => {}
        }
    }

    fn path(&mut self, path: &Path, mode: u8, cx: &Context<'_>) {
        let r = TypeRef {
            path: path.clone(),
            args: Vec::new(),
        };
        self.named(&r, mode, cx);
    }

    /// Names the declaration or the type parameter `r` does in `cx`, as
    /// `mode`, and each argument as the declaration names its parameter.
    fn named(&mut self, r: &TypeRef, mode: u8, cx: &Context<'_>) {
        let loc = match self.sym.resolve(&r.path, cx) {
            Some(Target::TypeParam) => {
                let name = r.path.segments[0].as_str();
                if let Some(p) = self.scope.iter_mut().rev().find(|p| p.0 == name) {
                    p.1 |= mode;
                }
                return;
            }
            Some(Target::Decl(loc, _)) => loc.clone(),
            _ => return,
        };
        let lib = self.sym.lib_of(&r.path, cx);
        let Some(&i) = self.index.get(&(lib, loc)) else {
            return;
        };
        self.hits.push((i, mode));
        for (p, arg) in r.args.iter().enumerate() {
            let mut named = 0;
            for (b, bit) in BITS.into_iter().enumerate() {
                if mode & bit != 0 {
                    named |= self.sites[i].usage[b].get(p).copied().unwrap_or(0);
                }
            }
            // An argument of no parameter. A parameter no member names
            // is a value by [`Walk::usages`].
            if mode & VALUE != 0 && p >= self.sites[i].usage[0].len() {
                named |= VALUE;
            }
            if named != 0 {
                self.ty(arg, named, cx);
            }
        }
    }
}

/// Whether `m` is a property an index reads: an instance getter, or the
/// `@js(index)` reader of an open map.
pub fn is_property(m: &Member) -> bool {
    !m.is_static && (matches!(m.kind, MemberKind::Get(_)) || m.indexing() == Some(Indexing::Get))
}

/// Makes the interface `c` the `type interface` it is where it is reached
/// as a map alone: what it is declared with and its properties, which a
/// `keyof` and an index read, and nothing that builds, writes or tests a
/// value.
pub fn as_map(c: &mut Class) {
    c.type_level = true;
    c.members.retain(is_property);
    c.assoc.clear();
    c.meta
        .attrs
        .js
        .retain(|e| !matches!(e, JsEntry::Instance(_)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str) -> Location {
        Location {
            module: None,
            path: name.split('.').map(Into::into).collect(),
        }
    }

    fn real(src: &str, named: &[&str]) -> Reach {
        let ir = crate::text::parse(&format!("ir 1;\n{src}")).unwrap();
        let named: Vec<Location> = named.iter().map(|n| at(n)).collect();
        let roots = Roots::Real {
            named: &named,
            erased: &[],
        };
        reach(&ir, &[], roots)
    }

    const MAPS: &str = "interface E { get type(): str; }
        interface Read { get depth(): f64; }
        interface Unread { get depth(): f64; }
        interface Indexed { get detail(): Read; }
        interface Keyed { get detail(): Unread; }
        class Bus {
          indexed<K in keyof Indexed>(type: K, value: Indexed[K] = Any);
          keyed<K in keyof Keyed>(type: K);
        }";

    #[test]
    fn an_index_reads_the_maps_properties_and_a_keyof_does_not() {
        let r = real(MAPS, &[]);
        assert_eq!(r.bits(&at("Indexed")), KEYED | PROPS);
        assert_eq!(r.bits(&at("Keyed")), KEYED);
        assert!(r.type_level(&at("Indexed")) && r.type_level(&at("Keyed")));
        assert_eq!(r.via(None, &at("Read"), VALUE), Some("`Indexed`"));
        // Nothing real reaches it: it is kept whole, as a value.
        assert_eq!(
            r.via(None, &at("Unread"), VALUE),
            Some("no declaration: it is kept whole")
        );
        assert_eq!(r.via(None, &at("Keyed"), KEYED), Some("`Bus`"));
    }

    #[test]
    fn what_nothing_real_reaches_is_a_value_with_what_it_names() {
        let r = real(
            "interface E { get type(): str; }
             interface Held { get open(): E; }
             interface Holder { get held(): Held; }
             interface OnlyKeyed { get open(): E; }
             interface Keyer { on<K in keyof OnlyKeyed>(k: K); }
             on<K in keyof Held>(type: K);",
            &[],
        );
        assert_eq!(r.bits(&at("Held")), KEYED | VALUE);
        assert_eq!(r.via(None, &at("Held"), VALUE), Some("`Holder`"));
        // A map only what is kept names is kept too: nothing real reaches it.
        assert_eq!(r.bits(&at("OnlyKeyed")) & VALUE, VALUE);
    }

    #[test]
    fn a_type_argument_is_reached_as_its_parameter_is_named() {
        let r = real(
            "interface E { get type(): str; }
             interface Rec { @js(index) at(key: str): Any?; }
             interface M { get open(): E; }
             interface Inner { get open(): E; }
             interface Held { get open(): E; }
             interface Tagged { get open(): E; }
             class Target<T: Rec> { on<K in keyof T>(k: K, f: fn(T[K] = Any)); }
             class Mid<U: Rec> extends Target<U> {}
             class Holder<T> { get held(): T; }
             class Tag<T> {}
             class Socket extends Target<M> {}
             class Deep extends Mid<Inner> {}
             take(h: Holder<Held>, t: Tag<Tagged>);",
            &[],
        );
        assert_eq!(r.bits(&at("M")), KEYED | PROPS);
        assert_eq!(r.bits(&at("Inner")), KEYED | PROPS);
        assert_eq!(r.bits(&at("Rec")), KEYED | PROPS);
        assert_eq!(r.bits(&at("Held")), VALUE);
        // A parameter nothing names says nothing of its argument.
        assert_eq!(r.bits(&at("Tagged")), VALUE);
    }

    #[test]
    fn an_alias_is_reached_as_what_it_stands_for() {
        let r = real(
            "interface E { get type(): str; }
             interface M { get open(): E; }
             interface N { get open(): E; }
             type A = M;
             type B = N;
             type Of<T> = T?;
             on<K in keyof A>(k: K);
             take(b: B, of: Of<E>);",
            &[],
        );
        assert!(r.type_level(&at("M")));
        assert_eq!(r.bits(&at("N")), VALUE);
        assert_eq!(r.bits(&at("E")), VALUE);
    }

    #[test]
    fn a_named_root_and_a_js_value_are_values() {
        let src = "interface E { get type(): str; }
             interface M { get open(): E; }
             interface S { static make(): S; get open(): E; }
             interface N { static const READ: u32 = 1; get open(): E; }
             interface O { @js(object) new(); get open(): E?; }
             class C { get open(): E; }
             on<K in keyof M, J in keyof S, L in keyof O, I in keyof C, H in keyof N>(k: K, j: J, l: L, i: I, h: H);";
        let r = real(src, &[]);
        assert!(r.type_level(&at("M")) && r.type_level(&at("O")));
        assert!(!r.type_level(&at("S")) && !r.type_level(&at("C")));
        // A constant is of a JS value, as a static is.
        assert!(!r.type_level(&at("N")));
        assert!(!real(src, &["M"]).type_level(&at("M")));
    }

    #[test]
    fn a_map_is_reached_through_the_one_that_extends_it() {
        let r = real(
            "interface E { get type(): str; }
             interface Base { get abort(): E; }
             interface Sub extends Base { get change(): E; }
             interface Bag extends BaseBag { get own(): str?; }
             interface BaseBag { get base(): str?; }
             on<K in keyof Sub>(k: K, f: fn(Sub[K] = E));
             has<K in keyof BaseBag>(k: K);
             take(bag: Bag);",
            &[],
        );
        assert_eq!(r.bits(&at("Base")), KEYED | PROPS);
        assert_eq!(r.bits(&at("BaseBag")), KEYED | VALUE);
    }

    const REC: &str = "interface Ev { get type(): str; }
        interface Rec { @js(index) at(key: str): Any?; }
        interface M { get open(): Ev; }";

    #[test]
    fn a_cycle_of_generics_settles_whatever_their_order() {
        // `Z` keys `T`, and `X` and `Y` pass it on, round to `Z` again.
        let x = "interface X<T: Rec> { get p(): Y<T>; }";
        let y = "interface Y<T: Rec> { get q(): Z<T>; }";
        let z = "interface Z<T: Rec> {
            f<K in keyof T>(k: K);
            g<K in keyof X<T>>(k: K, v: X<T>[K] = Any);
        }";
        let orders = [
            [x, y, z],
            [x, z, y],
            [y, x, z],
            [y, z, x],
            [z, x, y],
            [z, y, x],
        ];
        for order in orders {
            for root in ["X", "Y", "Z"] {
                let src = format!("{REC}\n{}\nget root(): {root}<M>;", order.join("\n"));
                let r = real(&src, &[]);
                assert_eq!(r.bits(&at("M")), KEYED, "{src}");
            }
        }
    }

    #[test]
    fn a_generic_that_names_itself_names_its_parameter_as_its_members_do() {
        let r = real(
            &format!(
                "{REC}
                 interface M2 {{ get open(): Ev; }}
                 class Emitter<T: Rec> {{ on<K in keyof T>(k: K, f: fn(T[K] = Ev)): Emitter<T>; }}
                 class Hub<T: Rec> {{ on<K in keyof T>(k: K); get sub(): Sub<T>; }}
                 class Sub<T: Rec> {{ get hub(): Hub<T>; }}
                 get e(): Emitter<M>;
                 get h(): Hub<M2>;"
            ),
            &[],
        );
        assert_eq!(r.bits(&at("M")), KEYED | PROPS);
        assert_eq!(r.bits(&at("M2")), KEYED);
    }

    #[test]
    fn a_parameter_no_member_names_is_a_value_through_what_it_is_passed_to() {
        let src = format!(
            "{REC}
             interface M2 {{ get open(): Ev; }}
             interface Empty<T> {{}}
             class Holds<T: Rec> {{ on<K in keyof T>(k: K); get held(): Empty<T>; }}
             class Ping<T> {{ get pong(): Pong<T>; }}
             class Pong<T> {{ get ping(): Ping<T>; }}
             get h(): Holds<M>;
             get p(): Ping<M2>;
             on<K in keyof M, J in keyof M2>(k: K, j: J);"
        );
        let r = real(&src, &[]);
        assert_eq!(r.bits(&at("M")), KEYED | VALUE);
        // Round a cycle nothing names it either.
        assert_eq!(r.bits(&at("M2")), KEYED | VALUE);
    }

    fn erasing(src: &str, erased: &[Erased]) -> Reach {
        let ir = crate::text::parse(&format!("ir 1;\n{src}")).unwrap();
        let roots = Roots::Real { named: &[], erased };
        reach(&ir, &[], roots)
    }

    fn erased(owner: Option<&str>, when: u8, names: ErasedName) -> Erased {
        Erased {
            how: VALUE,
            owner: owner.map(at),
            when,
            names,
        }
    }

    #[test]
    fn an_erased_type_parameter_is_a_value_where_its_owner_is_reached_for_it() {
        let src =
            format!("{REC}\nclass Store<T: Rec> {{ at<K in keyof T>(k: K); }}\nget s(): Store<M>;");
        let param = || ErasedName::Param("T".into());
        assert_eq!(erasing(&src, &[]).bits(&at("M")), KEYED);
        let stated = [erased(Some("Store"), VALUE, param())];
        assert_eq!(erasing(&src, &stated).bits(&at("M")), KEYED | VALUE);
        // A map's property is read by an index alone.
        let stated = [erased(Some("Store"), PROPS, param())];
        assert_eq!(erasing(&src, &stated).bits(&at("M")), KEYED);
    }

    #[test]
    fn an_erased_map_of_a_parameter_the_ir_names_nowhere_leaves_it_a_value() {
        // The IR alone has `T` named by nothing, so a value: what was
        // erased of it only adds to that.
        let src = "interface E { get type(): str; }
             interface M { get open(): E; }
             class Store<T = M> { run(): Any; }";
        let mut map = erased(Some("Store"), VALUE, ErasedName::Param("T".into()));
        map.how = KEYED | PROPS;
        let r = erasing(src, &[map]);
        assert_eq!(r.bits(&at("M")) & VALUE, VALUE);
    }

    #[test]
    fn an_erased_index_reads_properties_and_makes_no_map() {
        let src = "interface E { get type(): str; }
             interface M { get open(): E; }
             class Real { run(): Any; }";
        let mut index = erased(Some("Real"), VALUE, ErasedName::Decl(at("M")));
        index.how = KEYED | PROPS;
        let r = erasing(src, &[index.clone()]);
        // The IR keys `M` nowhere, so it is as it was: kept whole.
        assert!(!r.type_level(&at("M")));
        assert_eq!(r.bits(&at("E")), VALUE);
        // Where the IR does, the properties the erased index read are
        // values and `M` is the map the IR states.
        let keyed = format!("{src}\non<K in keyof M>(k: K);");
        let r = erasing(&keyed, &[index]);
        assert!(r.type_level(&at("M")));
        assert_eq!(r.bits(&at("E")), VALUE);
    }

    #[test]
    fn an_erased_type_is_followed_as_its_owner_is_reached() {
        let src = "interface E { get type(): str; }
             interface M { get open(): E; }
             interface N { get open(): E; }
             interface Api { get<K in keyof N>(k: K); }
             class Real { on<K in keyof M>(k: K); }";
        let decl = |name: &str| ErasedName::Decl(at(name));
        // Of a class, which is real.
        let r = erasing(src, &[erased(Some("Real"), VALUE, decl("M"))]);
        assert!(!r.type_level(&at("M")));
        // Of a function, with no declaration to be reached.
        let r = erasing(src, &[erased(None, VALUE, decl("M"))]);
        assert!(!r.type_level(&at("M")));
        // Of an interface nothing reaches, it makes nothing real: what
        // `Api` keys is kept whole with it.
        let r = erasing(src, &[erased(Some("E"), VALUE, decl("Api"))]);
        assert!(!r.type_level(&at("N")));
        assert!(r.type_level(&at("M")));
        // Of a map, where an index reads its properties.
        let src = format!("{src}\nclass Reads {{ at<K in keyof M>(k: K): M[K] = E; }}");
        let r = erasing(&src, &[erased(Some("M"), VALUE, decl("N"))]);
        assert_eq!(r.bits(&at("Api")), VALUE);
        assert!(!r.type_level(&at("N")));
        let r = erasing(&src, &[erased(Some("M"), VALUE | PROPS, decl("Api"))]);
        assert!(r.type_level(&at("N")));
    }

    #[test]
    fn an_erased_type_of_an_enum_and_of_no_declaration_is_followed() {
        let src = "interface E { get type(): str; }
             interface M { get open(): E; }
             interface Api { get<K in keyof M>(k: K); }
             enum Listener { Str(str); Fn(fn()); }
             class Real { on<K in keyof M>(k: K); take(l: Listener); }";
        let decl = |name: &str| ErasedName::Decl(at(name));
        // Of an enum, as it is reached.
        let r = erasing(src, &[erased(Some("Listener"), VALUE, decl("M"))]);
        assert!(!r.type_level(&at("M")));
        // Of a declaration the IR doesn't have, which nothing reaches:
        // what it named is kept whole, and makes nothing real.
        let r = erasing(src, &[erased(Some("Gone"), VALUE, decl("M"))]);
        assert!(!r.type_level(&at("M")));
        let r = erasing(src, &[erased(Some("Gone"), VALUE, decl("Api"))]);
        assert!(r.type_level(&at("M")));
        assert_eq!(
            r.via(None, &at("Api"), VALUE),
            Some("no declaration: it is kept whole")
        );
    }

    #[test]
    fn an_erased_type_leaves_a_parameter_the_ir_names_nowhere_a_value() {
        // `Emitter` keys its parameter, and the erased type passes `X`
        // to it: the IR alone has `X` a value, as the stated walk does.
        let emitter = "class Emitter<T: Rec> { on<K in keyof T>(k: K); }";
        let passed = ErasedName::Type(crate::text::parse_type("Emitter<X>").unwrap());
        let class = format!("{REC}\n{emitter}\nclass Sock<X: Rec> {{ m(); }}\nget s(): Sock<M>;");
        let r = erasing(&class, &[erased(Some("Sock"), VALUE, passed.clone())]);
        assert_eq!(r.bits(&at("M")), KEYED | VALUE);
        let alias = format!("{REC}\n{emitter}\ntype L<X: Rec> = fn(Ev);\nget l(): L<M>;");
        let r = erasing(&alias, &[erased(Some("L"), VALUE, passed.clone())]);
        assert_eq!(r.bits(&at("M")), KEYED | VALUE);
        // One the IR names is as it names it, and as the type does.
        let named = format!(
            "{REC}\n{emitter}\nclass Sock<X: Rec> {{ at<K in keyof X>(k: K); }}\nget s(): Sock<M>;"
        );
        let r = erasing(&named, &[erased(Some("Sock"), VALUE, passed)]);
        assert_eq!(r.bits(&at("M")), KEYED);
    }

    #[test]
    fn the_stated_walk_is_from_every_declaration_but_a_type_interface() {
        let ir = "ir 1;
             interface E { get type(): str; }
             type interface M { get open(): E; }
             type interface Bad { get open(): E; }
             interface Holder { get bad(): Bad; }
             on<K in keyof M>(k: K);";
        let ir = crate::text::parse(ir).unwrap();
        let r = reach(&ir, &[], Roots::Stated);
        assert_eq!(r.bits(&at("M")), KEYED);
        assert_eq!(r.bits(&at("Bad")), VALUE);
        assert_eq!(r.via(None, &at("Bad"), VALUE), Some("`Holder`"));
    }
}
