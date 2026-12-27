"""Runs a painting program safely. First wall: an allowlist of Python. Second wall: the container, with no network."""
import ast, inspect, math, random, signal
from .oil import Canvas, PaintError, mix

TOOLS = "ground stroke dab fill ellipse smudge glow".split()
SAFE = dict(abs=abs, min=min, max=max, sum=sum, len=len, range=range, enumerate=enumerate, zip=zip, round=round, int=int, float=float, list=list, tuple=tuple, dict=dict, sorted=sorted, reversed=reversed, bool=bool, str=str, print=lambda *a, **k: None)
MATH = "sin cos tan atan2 sqrt pi exp log pow hypot radians degrees floor ceil atan asin acos fabs fmod tau".split()
RAND = "random uniform randint choice gauss shuffle sample triangular".split()
METHODS = {"append", "extend", "insert", "pop", "reverse", "sort", "copy", "items", "keys", "values", "get", "index", "join", "replace", "split", "strip", "lower", "upper", "startswith", "endswith", "count"}
BAD = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.With, ast.Try, ast.Delete, ast.Raise, ast.JoinedStr)


def _kind(f):
    """Harmless slips do not lose a painting: an argument this brush does not have is ignored, and one given twice keeps its first value."""
    P = [p for p in inspect.signature(f).parameters if not p.startswith("_")]
    def g(*a, **k): return f(*a[:len(P)], **{q: v for q, v in k.items() if q in P[len(a):]})
    return g


class _NS:
    def __init__(self, **k): self.__dict__.update(k)


def check(code):
    if len(code) > 12000: return "the program is longer than 12000 characters"
    try: tree = ast.parse(code)
    except (SyntaxError, ValueError) as e: return f"SyntaxError on line {getattr(e, 'lineno', '?')}: {getattr(e, 'msg', e)}"
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if all(a.name in ("math", "random") and not a.asname for a in n.names) and isinstance(n, ast.Import): continue
            if isinstance(n, ast.ImportFrom) and n.module in ("math", "random") and not n.level and all(not a.asname and a.name != "random" and a.name in MATH + RAND for a in n.names): continue
            return "imports are not allowed (math and random are already there)"
        if isinstance(n, BAD): return f"{type(n).__name__} is not allowed"
        if isinstance(n, ast.Attribute):
            ok = n.attr in METHODS or (isinstance(n.value, ast.Name) and ((n.value.id == "math" and n.attr in MATH) or (n.value.id == "random" and n.attr in RAND)))
            if not ok: return f".{n.attr} is not allowed"
        if isinstance(n, ast.Name) and n.id.startswith("_") and n.id != "_": return f"name {n.id} is not allowed"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in TOOLS and any(k.arg and k.arg.startswith("_") for k in n.keywords): return "unknown argument"
    return None


class _NoImports(ast.NodeTransformer):
    """math and random are already there, so an allowed import does nothing."""
    def visit_Import(self, n): return ast.copy_location(ast.Pass(), n)
    visit_ImportFrom = visit_Import


def _late(*_): raise PaintError("the program took too long")


def run(canvas, code, seconds=30):
    """Paint `code` on the canvas. Returns None, or one sentence saying what went wrong. Strokes made before an error stay."""
    bad = check(code)
    if bad: return bad
    tree = _NoImports().visit(ast.parse(code))
    R = random.Random(canvas.seed * 31 + canvas.k); ns = {m: getattr(math, m) for m in MATH} | {r: getattr(R, r) for r in RAND} | {t: _kind(getattr(canvas, t)) for t in TOOLS}
    ns.update(SAFE, mix=mix, math=_NS(**{m: getattr(math, m) for m in MATH}), random=_NS(**{r: getattr(R, r) for r in RAND}), rand=lambda a=1.0, b=None: R.uniform(0, a) if b is None else R.uniform(a, b), sin=math.sin, cos=math.cos, pi=math.pi, sqrt=math.sqrt, __builtins__={})
    old = signal.signal(signal.SIGALRM, _late); signal.setitimer(signal.ITIMER_REAL, seconds)
    try: exec(compile(tree, "<painting>", "exec"), ns); return None
    except PaintError as e: return str(e)
    except Exception as e:
        tb = e.__traceback__; line = "?"
        while tb:
            if tb.tb_frame.f_code.co_filename == "<painting>": line = tb.tb_lineno
            tb = tb.tb_next
        return f"{type(e).__name__} on line {line}: {str(e)[:200]}"
    finally: signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)
