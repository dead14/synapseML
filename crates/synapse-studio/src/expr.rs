use std::f64::consts::PI;

use synapse_autodiff::Var;
use synapse_equations::{Axis, FieldContext};

/// Differentiable AST node supporting both scalar coordinate evaluation (for IC/BC)
/// and reverse/mixed-mode AD evaluation over [`FieldContext`] (for custom ODE/PDE residuals).
#[derive(Debug, Clone)]
pub enum Expr {
    Num(f64),
    Sym(String),
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Call(String, Box<Expr>),
}

impl Expr {
    /// Parse a human-written math expression such as `u_t + u * u_x - 0.02 * u_xx`
    /// or `sin(pi * x)`. Supports an optional `lhs = rhs` form converted to `(lhs) - (rhs)`.
    pub fn parse(input: &str) -> Result<Self, String> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err("Expression cannot be empty".into());
        }
        if let Some((lhs, rhs)) = trimmed.split_once('=') {
            let l = Self::parse_single(lhs)?;
            let r = Self::parse_single(rhs)?;
            return Ok(Expr::Sub(Box::new(l), Box::new(r)));
        }
        Self::parse_single(trimmed)
    }

    fn parse_single(input: &str) -> Result<Self, String> {
        let tokens = tokenize(input)?;
        let mut p = Parser { tokens, pos: 0 };
        let expr = p.parse_add_sub()?;
        if p.pos < p.tokens.len() {
            return Err(format!("Unexpected token '{:?}' in expression", p.tokens[p.pos]));
        }
        Ok(expr)
    }

    /// Check whether this expression references trainable inverse parameter (`alpha`, `nu`, `k`, `p0`).
    pub fn uses_inverse_param(&self) -> bool {
        match self {
            Expr::Sym(s) => matches!(s.as_str(), "p0" | "alpha" | "nu" | "k"),
            Expr::Neg(a) | Expr::Call(_, a) => a.uses_inverse_param(),
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Pow(a, b) => a.uses_inverse_param() || b.uses_inverse_param(),
            Expr::Num(_) => false,
        }
    }

    /// Evaluate a coordinate expression (e.g. IC `sin(pi * x)` or BC `0.0`) as `f64`.
    pub fn eval_scalar(&self, x: f64, t: f64) -> Result<f64, String> {
        match self {
            Expr::Num(v) => Ok(*v),
            Expr::Sym(s) => match s.as_str() {
                "x" => Ok(x),
                "t" => Ok(t),
                "pi" => Ok(PI),
                "e" => Ok(std::f64::consts::E),
                other => Err(format!(
                    "Unknown coordinate symbol '{other}' (allowed in IC/BC: x, t, pi, e)"
                )),
            },
            Expr::Neg(a) => Ok(-a.eval_scalar(x, t)?),
            Expr::Add(a, b) => Ok(a.eval_scalar(x, t)? + b.eval_scalar(x, t)?),
            Expr::Sub(a, b) => Ok(a.eval_scalar(x, t)? - b.eval_scalar(x, t)?),
            Expr::Mul(a, b) => Ok(a.eval_scalar(x, t)? * b.eval_scalar(x, t)?),
            Expr::Div(a, b) => Ok(a.eval_scalar(x, t)? / b.eval_scalar(x, t)?),
            Expr::Pow(a, b) => Ok(a.eval_scalar(x, t)?.powf(b.eval_scalar(x, t)?)),
            Expr::Call(name, arg) => {
                let v = arg.eval_scalar(x, t)?;
                match name.as_str() {
                    "sin" => Ok(v.sin()),
                    "cos" => Ok(v.cos()),
                    "tanh" => Ok(v.tanh()),
                    "exp" => Ok(v.exp()),
                    "ln" | "log" => Ok(v.ln()),
                    "sqrt" => Ok(v.sqrt()),
                    "abs" => Ok(v.abs()),
                    other => Err(format!("Unsupported function '{other}'")),
                }
            }
        }
    }

    /// Validate that all symbols & functions in a PDE/ODE residual are known before training starts.
    pub fn validate_residual(&self, has_inverse_param: bool) -> Result<(), String> {
        match self {
            Expr::Num(_) => Ok(()),
            Expr::Sym(s) => match s.as_str() {
                "u" | "u_t" | "ut" | "u_x" | "ux" | "u_tt" | "utt" | "u_xx" | "uxx" | "lap"
                | "x" | "t" | "pi" | "e" => Ok(()),
                "p0" | "alpha" | "nu" | "k" => {
                    if has_inverse_param {
                        Ok(())
                    } else {
                        Err(format!(
                            "Symbol '{s}' is an inverse parameter; enable 'Discover unknown parameter' or replace it with a number"
                        ))
                    }
                }
                other => Err(format!(
                    "Unknown symbol '{other}'. Supported: u, u_t, u_x, u_xx, u_tt, x, t, pi, alpha/nu/k/p0"
                )),
            },
            Expr::Neg(a) => a.validate_residual(has_inverse_param),
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b) => {
                a.validate_residual(has_inverse_param)?;
                b.validate_residual(has_inverse_param)
            }
            Expr::Pow(a, b) => {
                a.validate_residual(has_inverse_param)?;
                match b.as_ref() {
                    Expr::Num(_) => Ok(()),
                    Expr::Neg(inner) if matches!(inner.as_ref(), Expr::Num(_)) => Ok(()),
                    _ => Err("Exponent in '^' must be a constant number (e.g. u^2)".into()),
                }
            }
            Expr::Call(name, arg) => {
                match name.as_str() {
                    "sin" | "cos" | "tanh" | "exp" | "ln" | "log" | "sqrt" | "abs" => {
                        arg.validate_residual(has_inverse_param)
                    }
                    other => Err(format!(
                        "Unsupported function '{other}'. Supported: sin, cos, tanh, exp, ln, sqrt, abs"
                    )),
                }
            }
        }
    }

    /// Evaluate the expression as a differentiable [`Var`] node inside [`FieldContext`].
    pub fn eval_residual(&self, ctx: &mut FieldContext<'_>) -> Var {
        match self {
            Expr::Num(v) => ctx.tape().constant(*v),
            Expr::Sym(s) => match s.as_str() {
                "u" => ctx.u(),
                "u_t" | "ut" => ctx.grad(Axis::Time),
                "u_x" | "ux" => ctx.grad(Axis::X),
                "u_tt" | "utt" => ctx.grad2(Axis::Time),
                "u_xx" | "uxx" => ctx.grad2(Axis::X),
                "lap" => ctx.laplacian(),
                "x" => {
                    let v = ctx.coord(Axis::X);
                    ctx.tape().constant(v)
                }
                "t" => {
                    let v = ctx.coord(Axis::Time);
                    ctx.tape().constant(v)
                }
                "pi" => ctx.tape().constant(PI),
                "e" => ctx.tape().constant(std::f64::consts::E),
                "p0" | "alpha" | "nu" | "k" => ctx.param(0),
                _ => ctx.tape().constant(0.0),
            },
            Expr::Neg(a) => {
                let va = a.eval_residual(ctx);
                ctx.tape().neg(va)
            }
            Expr::Add(a, b) => {
                let va = a.eval_residual(ctx);
                let vb = b.eval_residual(ctx);
                ctx.add(va, vb)
            }
            Expr::Sub(a, b) => {
                let va = a.eval_residual(ctx);
                let vb = b.eval_residual(ctx);
                ctx.sub(va, vb)
            }
            Expr::Mul(a, b) => {
                let va = a.eval_residual(ctx);
                let vb = b.eval_residual(ctx);
                ctx.mul(va, vb)
            }
            Expr::Div(a, b) => {
                let va = a.eval_residual(ctx);
                let vb = b.eval_residual(ctx);
                ctx.tape().div(va, vb)
            }
            Expr::Pow(a, b) => {
                let va = a.eval_residual(ctx);
                let p = match b.as_ref() {
                    Expr::Num(n) => *n,
                    Expr::Neg(inner) => match inner.as_ref() {
                        Expr::Num(n) => -*n,
                        _ => 1.0,
                    },
                    _ => 1.0,
                };
                if (p - 2.0).abs() < 1e-12 {
                    ctx.tape().square(va)
                } else if (p.round() - p).abs() < 1e-12 {
                    ctx.tape().powi(va, p.round() as i32)
                } else {
                    ctx.tape().powf(va, p)
                }
            }
            Expr::Call(name, arg) => {
                let va = arg.eval_residual(ctx);
                match name.as_str() {
                    "sin" => ctx.tape().sin(va),
                    "cos" => ctx.tape().cos(va),
                    "tanh" => ctx.tape().tanh(va),
                    "exp" => ctx.tape().exp(va),
                    "ln" | "log" => ctx.tape().ln(va),
                    "sqrt" => ctx.tape().sqrt(va),
                    "abs" => ctx.tape().abs(va),
                    _ => va,
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                i += 1;
                if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                    i += 1;
                }
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let s: String = chars[start..i].iter().collect();
            let val: f64 = s
                .parse()
                .map_err(|_| format!("Invalid number literal '{s}'"))?;
            tokens.push(Token::Num(val));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Token::Ident(ident.to_lowercase()));
            continue;
        }
        match ch {
            '+' => tokens.push(Token::Plus),
            '-' => tokens.push(Token::Minus),
            '*' => tokens.push(Token::Star),
            '/' => tokens.push(Token::Slash),
            '^' => tokens.push(Token::Caret),
            '(' => tokens.push(Token::LParen),
            ')' => tokens.push(Token::RParen),
            other => return Err(format!("Unexpected character '{other}' in formula")),
        }
        i += 1;
    }

    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn parse_add_sub(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_mul_div()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.pos += 1;
                    let right = self.parse_mul_div()?;
                    left = Expr::Add(Box::new(left), Box::new(right));
                }
                Some(Token::Minus) => {
                    self.pos += 1;
                    let right = self.parse_mul_div()?;
                    left = Expr::Sub(Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_mul_div(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.pos += 1;
                    let right = self.parse_unary()?;
                    left = Expr::Mul(Box::new(left), Box::new(right));
                }
                Some(Token::Slash) => {
                    self.pos += 1;
                    let right = self.parse_unary()?;
                    left = Expr::Div(Box::new(left), Box::new(right));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Token::Minus) => {
                self.pos += 1;
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            let exp = self.parse_unary()?;
            Ok(Expr::Pow(Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek().cloned() {
            Some(Token::Num(v)) => {
                self.pos += 1;
                Ok(Expr::Num(v))
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    let arg = self.parse_add_sub()?;
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        return Err(format!("Missing closing ')' after function '{name}'"));
                    }
                    self.pos += 1;
                    Ok(Expr::Call(name, Box::new(arg)))
                } else {
                    Ok(Expr::Sym(name))
                }
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let inner = self.parse_add_sub()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("Missing closing ')'".into());
                }
                self.pos += 1;
                Ok(inner)
            }
            other => Err(format!("Expected expression, found {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pde_and_ic_expressions() {
        let e = Expr::parse("u_t + u * u_x - 0.02 * u_xx = 0").unwrap();
        assert!(e.validate_residual(false).is_ok());

        let inv = Expr::parse("u_t - alpha * u_xx").unwrap();
        assert!(inv.uses_inverse_param());
        assert!(inv.validate_residual(true).is_ok());
        assert!(inv.validate_residual(false).is_err());

        let ic = Expr::parse("sin(pi * x)").unwrap();
        assert!((ic.eval_scalar(0.5, 0.0).unwrap() - 1.0).abs() < 1e-12);
    }
}
