//! The declarations a source names where a value is typed.
//!
//! The producer reads some types less precisely than they are written: a
//! conditional type is `Any`, a `this` parameter and a type predicate are
//! dropped, an argument a lib's declaration doesn't take is gone. What
//! such a type named is a value's all the same, and the IR no longer says
//! so. Each name is therefore noted as it is written, by a walk of the
//! file that no conversion of a type has to hand anything on to: every
//! type reference, but where no value of what it names is typed.
//!
//! * The operand of a `keyof` and the object of an indexed access name a
//!   map, and the constraint and default of a type parameter what its
//!   arguments are, which is a value's as the parameter is.
//! * A parent of an interface is a value's as the interface is. One a
//!   class `implements` is noted: each of the class's values is one.
//! * An argument is noted with the generics it is an argument of: of one
//!   the input declares, it is a value's as that declaration names its
//!   parameter, which the IR states.
//! * Inside a type the producer reads as none of these, a conditional or
//!   a mapped type, a `this` parameter, a type predicate or a constructor
//!   type, every name is noted, whatever it is an operand or an argument
//!   of.

use oxc_ast::ast::*;
use oxc_ast::AstKind;
use oxc_ast_visit::{walk, Visit};

use crate::parse::scope::ScopeArena;
use crate::parse::types::collect_type_name_path;

/// A name written where a value is typed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Valued {
    /// The declaration whose type parameter `name` is, for one.
    pub(crate) owner: Option<String>,
    pub(crate) name: String,
    /// The generics it is an argument of, outermost first.
    pub(crate) via: Vec<String>,
}

/// Notes each name `program` writes where a value is typed, and each type
/// it declares.
pub(crate) fn note_valued(program: &Program<'_>, scopes: &mut ScopeArena) {
    let mut names = Names {
        scopes,
        owners: Vec::new(),
        locals: Vec::new(),
        marks: Vec::new(),
        via: Vec::new(),
        whole: 0,
    };
    names.visit_program(program);
}

struct Names<'s> {
    scopes: &'s mut ScopeArena,
    /// The declarations the walk is inside, each with its type parameters.
    owners: Vec<(String, Vec<String>)>,
    /// The type parameters of the signatures the walk is inside, and the
    /// names a mapped type and an `infer` bind.
    locals: Vec<String>,
    /// How many `locals` each signature the walk is inside started with.
    marks: Vec<usize>,
    via: Vec<String>,
    /// How many types that are read as no type of theirs the walk is
    /// inside.
    whole: usize,
}

fn tparams(ps: &Option<oxc_allocator::Box<'_, TSTypeParameterDeclaration<'_>>>) -> Vec<String> {
    let ps = ps.iter().flat_map(|ps| &ps.params);
    ps.map(|p| p.name.name.to_string()).collect()
}

impl Names<'_> {
    fn note(&mut self, head: &str, rest: &[String]) -> String {
        let name = rest.last().map_or(head, String::as_str).to_string();
        if rest.is_empty() && self.locals.iter().any(|l| l == head) {
            return name;
        }
        let owner = match self.owners.last() {
            Some((owner, ps)) if rest.is_empty() && ps.iter().any(|p| p == head) => {
                Some(owner.clone())
            }
            _ => None,
        };
        let via = match self.whole {
            0 => self.via.clone(),
            _ => Vec::new(),
        };
        self.scopes.note_valued(Valued {
            owner,
            name: name.clone(),
            via,
        });
        name
    }

    fn args<'a>(
        &mut self,
        of: String,
        args: &Option<oxc_allocator::Box<'a, TSTypeParameterInstantiation<'a>>>,
    ) {
        let Some(args) = args else {
            return;
        };
        self.via.push(of);
        for arg in &args.params {
            self.visit_ts_type(arg);
        }
        self.via.pop();
    }

    fn inside(&mut self, read_whole: bool, walk: impl FnOnce(&mut Self)) {
        let locals = self.locals.len();
        self.whole += usize::from(read_whole);
        walk(self);
        self.whole -= usize::from(read_whole);
        self.locals.truncate(locals);
    }
}

impl<'a> Visit<'a> for Names<'_> {
    fn enter_node(&mut self, kind: AstKind<'a>) {
        let signature = matches!(
            kind,
            AstKind::Function(_)
                | AstKind::TSMethodSignature(_)
                | AstKind::TSCallSignatureDeclaration(_)
                | AstKind::TSConstructSignatureDeclaration(_)
                | AstKind::TSFunctionType(_)
                | AstKind::TSConstructorType(_)
        );
        if signature {
            self.marks.push(self.locals.len());
        }
    }

    fn leave_node(&mut self, kind: AstKind<'a>) {
        let signature = matches!(
            kind,
            AstKind::Function(_)
                | AstKind::TSMethodSignature(_)
                | AstKind::TSCallSignatureDeclaration(_)
                | AstKind::TSConstructSignatureDeclaration(_)
                | AstKind::TSFunctionType(_)
                | AstKind::TSConstructorType(_)
        );
        if signature {
            let locals = self.marks.pop().unwrap_or(0);
            self.locals.truncate(locals);
        }
    }

    // A signature's own: a declaration's are its owner's, taken there.
    fn visit_ts_type_parameter_declaration(&mut self, it: &TSTypeParameterDeclaration<'a>) {
        let names = it.params.iter().map(|p| p.name.name.to_string());
        self.locals.extend(names);
    }

    fn visit_ts_interface_declaration(&mut self, it: &TSInterfaceDeclaration<'a>) {
        self.scopes.note_declared(&it.id.name);
        let owner = (it.id.name.to_string(), tparams(&it.type_parameters));
        self.owners.push(owner);
        self.visit_ts_interface_body(&it.body);
        self.owners.pop();
    }

    fn visit_ts_type_alias_declaration(&mut self, it: &TSTypeAliasDeclaration<'a>) {
        self.scopes.note_declared(&it.id.name);
        let owner = (it.id.name.to_string(), tparams(&it.type_parameters));
        self.owners.push(owner);
        self.visit_ts_type(&it.type_annotation);
        self.owners.pop();
    }

    fn visit_ts_enum_declaration(&mut self, it: &TSEnumDeclaration<'a>) {
        self.scopes.note_declared(&it.id.name);
    }

    fn visit_class(&mut self, it: &Class<'a>) {
        let name = it.id.as_ref().map(|id| id.name.to_string());
        if let Some(name) = &name {
            self.scopes.note_declared(name);
        }
        let owner = (name.unwrap_or_default(), tparams(&it.type_parameters));
        self.owners.push(owner);
        if let Some(heritage) = &it.heritage {
            // A parent that is no name is no generic the input declares.
            let parent = match &heritage.expression {
                Expression::Identifier(id) => id.name.to_string(),
                _ => String::new(),
            };
            self.args(parent, &heritage.type_arguments);
        }
        for parent in &it.implements {
            let (head, rest) = collect_type_name_path(&parent.expression);
            let name = self.note(&head, &rest);
            self.args(name, &parent.type_arguments);
        }
        self.visit_class_body(&it.body);
        self.owners.pop();
    }

    fn visit_ts_type_reference(&mut self, it: &TSTypeReference<'a>) {
        let (head, rest) = collect_type_name_path(&it.type_name);
        let name = self.note(&head, &rest);
        self.args(name, &it.type_arguments);
    }

    fn visit_ts_type_operator(&mut self, it: &TSTypeOperator<'a>) {
        let keyof = it.operator == TSTypeOperatorOperator::Keyof;
        if !keyof || self.whole > 0 {
            walk::walk_ts_type_operator(self, it);
        }
    }

    fn visit_ts_indexed_access_type(&mut self, it: &TSIndexedAccessType<'a>) {
        match self.whole {
            0 => self.visit_ts_type(&it.index_type),
            _ => walk::walk_ts_indexed_access_type(self, it),
        }
    }

    fn visit_ts_type_parameter(&mut self, _: &TSTypeParameter<'a>) {}

    fn visit_ts_type_query(&mut self, _: &TSTypeQuery<'a>) {}

    fn visit_ts_conditional_type(&mut self, it: &TSConditionalType<'a>) {
        self.inside(true, |names| walk::walk_ts_conditional_type(names, it));
    }

    fn visit_ts_infer_type(&mut self, it: &TSInferType<'a>) {
        self.locals.push(it.type_parameter.name.name.to_string());
    }

    fn visit_ts_mapped_type(&mut self, it: &TSMappedType<'a>) {
        self.inside(true, |names| {
            names.locals.push(it.key.name.to_string());
            walk::walk_ts_mapped_type(names, it);
        });
    }

    fn visit_ts_this_parameter(&mut self, it: &TSThisParameter<'a>) {
        self.inside(true, |names| walk::walk_ts_this_parameter(names, it));
    }

    fn visit_ts_type_predicate(&mut self, it: &TSTypePredicate<'a>) {
        self.inside(true, |names| walk::walk_ts_type_predicate(names, it));
    }

    fn visit_ts_constructor_type(&mut self, it: &TSConstructorType<'a>) {
        self.inside(true, |names| walk::walk_ts_constructor_type(names, it));
    }
}
