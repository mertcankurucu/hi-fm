"""Version-independent code signatures used to pin copied implementations."""
import ast
import hashlib
from pathlib import Path

SEMLAFLOW = Path(__file__).resolve().parents[1]
ALIASES = {"hifm_eval.midi": "midi"}
IGNORED_FIELDS = {"type_params", "type_comment", "kind", "ctx"}


def _dump(node):
    if isinstance(node, ast.AST):
        fields = [f for f in node._fields if f not in IGNORED_FIELDS]
        return type(node).__name__ + "(" + ",".join(f + "=" + _dump(getattr(node, f, None)) for f in fields) + ")"
    if isinstance(node, list):
        return "[" + ",".join(_dump(x) for x in node) + "]"
    return repr(node)


class _Normalise(ast.NodeTransformer):
    """Drop docstrings and exception messages; map vendored import locations."""
    def generic_visit(self, node):
        super().generic_visit(node)
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
            node.body = body[1:]
        return node

    def visit_ImportFrom(self, node):
        node.module = ALIASES.get(node.module, node.module)
        return node

    def visit_Raise(self, node):
        self.generic_visit(node)
        if isinstance(node.exc, ast.Call):
            node.exc.args = []
        return node


def signature(source, name=None):
    tree = ast.parse(source)
    if name is not None:
        tree = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return hashlib.sha256(_dump(_Normalise().visit(tree)).encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
