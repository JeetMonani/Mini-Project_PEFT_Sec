import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Set, Tuple

import tree_sitter_c as tsc
import tree_sitter_cpp as tscpp
import tree_sitter_python as tspython
from tree_sitter import Language, Parser

LANGUAGES = {
    "C": Language(tsc.language()),
    "C++": Language(tscpp.language()),
    "Python": Language(tspython.language()),
}

C_CPP_SINKS: Set[str] = {
    "strcpy", "strncpy", "strcat", "strncat", "sprintf", "vsprintf", "snprintf",
    "gets", "scanf", "sscanf", "fscanf", "memcpy", "memmove", "memset", "bcopy",
    "malloc", "calloc", "realloc", "free", "alloca", "system", "popen", "execve",
    "execl", "execlp", "execvp", "dlopen", "printf", "fprintf", "vprintf",
    "syslog", "realpath", "mktemp", "tmpnam", "atoi", "atol", "strtol",
    "open", "fopen", "unlink", "chmod", "chown", "recv", "recvfrom", "read",
}

C_CPP_SINK_REGEX = re.compile(
    r"(?:^|_)(?:free|alloc|malloc|realloc|deinit|cpy|copy|sprintf|printf|exec|system|eval|unlink)(?:$|_)",
    re.IGNORECASE,
)

PY_SINKS: Set[str] = {
    "eval", "exec", "compile", "system", "popen", "Popen", "run", "call",
    "check_output", "check_call", "loads", "load", "unsafe_load", "execute",
    "executemany", "raw", "open", "urlopen", "Request", "md5", "sha1",
    "mktemp", "render_template_string", "mark_safe", "Path", "extractall",
    "extract", "rmtree", "unlink", "remove", "chmod", "fromstring", "parse",
    "join", "abspath", "realpath", "send_file", "redirect", "b64decode",
}

PRESERVED_IDENTIFIERS: Set[str] = {
    # C / C++ keywords & constants (guards error-recovered subtrees too)
    "NULL", "nullptr", "true", "false", "TRUE", "FALSE", "EOF", "stdin",
    "stdout", "stderr", "errno", "size_t", "ssize_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t",
    "std", "this", "sizeof", "offsetof", "new", "delete", "explicit", "virtual",
    "override", "final", "constexpr", "inline", "static", "const", "volatile",
    "extern", "register", "auto", "class", "struct", "union", "enum", "namespace",
    "template", "typename", "using", "public", "private", "protected", "try",
    "catch", "throw", "noexcept", "INT_MAX", "INT_MIN", "UINT_MAX",
    # Python builtins & common stdlib/security modules
    "self", "cls", "None", "True", "False", "len", "range", "str", "int",
    "float", "bytes", "bytearray", "list", "dict", "set", "tuple", "bool",
    "open", "print", "isinstance", "issubclass", "hasattr", "getattr",
    "setattr", "super", "Exception", "ValueError", "TypeError", "KeyError",
    "RuntimeError", "OSError", "IOError", "PermissionError",
    "os", "sys", "re", "io", "json", "pickle", "yaml", "subprocess", "shutil",
    "pathlib", "tempfile", "hashlib", "hmac", "secrets", "random", "urllib",
    "http", "socket", "ssl", "sqlite3", "tarfile", "zipfile", "xml", "html",
    "base64", "ctypes", "struct", "codecs", "logging", "math", "time",
    "datetime", "functools", "itertools", "collections", "typing", "flask",
    "django", "jinja2", "requests", "lxml", "sqlalchemy", "paramiko",
    "cryptography", "werkzeug", "fastapi", "starlette", "tornado", "aiohttp",
    "jwt", "boto3", "np", "pd", "numpy", "pandas",
}

BRANCH_NODES = {
    "if_statement", "switch_statement", "conditional_expression",
    "elif_clause", "try_statement", "except_clause", "catch_clause",
}
LOOP_NODES = {
    "for_statement", "for_range_loop", "while_statement", "do_statement",
    "list_comprehension", "dict_comprehension", "generator_expression",
}
PTR_MEM_NODES = {
    "pointer_expression", "subscript_expression", "pointer_declarator",
    "new_expression", "delete_expression",
}


@dataclass
class ASTResult:
    sanitized_code: str
    ast_summary: str
    symbol_map: Dict[str, str]     # VAR_0 -> original_name
    line_map: Dict[int, int]       # sanitized_line (1-idx) -> original_line (1-idx)
    sinks_found: List[str]
    effective_language: str
    parse_error: bool
    error_count: int

    def to_dict(self):
        return asdict(self)


def rehydrate_text(text: str, symbol_map: Dict[str, str]) -> str:
    """Replace VAR_x tokens in model explanation/patch with original identifiers."""
    if not text or not symbol_map:
        return text
    # Sort longest VAR key first so VAR_10 doesn't partially match VAR_1
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(symbol_map, key=len, reverse=True)) + r")\b"
    )
    return pattern.sub(lambda m: symbol_map[m.group(1)], text)


def rehydrate_lines(sanitized_lines: List[int], line_map: Dict[int, int]) -> List[int]:
    """Map sanitized 1-indexed line numbers back to original source line numbers."""
    out = []
    for ln in sanitized_lines:
        if ln in line_map:
            out.append(line_map[ln])
    return sorted(set(out))


class ASTPreprocessor:
    def __init__(self):
        self.parsers = {lang: Parser(l_obj) for lang, l_obj in LANGUAGES.items()}

    @staticmethod
    def _count_errors(root) -> int:
        if not root.has_error:
            return 0
        count = 0
        stack = [root]
        while stack:
            n = stack.pop()
            if n.type == "ERROR" or n.is_missing:
                count += 1
            for c in n.children:
                if c.has_error or c.is_missing:
                    stack.append(c)
        return count

    def _parse_best(self, code_bytes: bytes, language: str):
        lang = language if language in self.parsers else "C"
        tree = self.parsers[lang].parse(code_bytes)
        err_cnt = self._count_errors(tree.root_node)

        # Fallback: C snippets in BigVul/DiverseVul often contain C++ syntax
        if lang == "C" and err_cnt > 0:
            cpp_tree = self.parsers["C++"].parse(code_bytes)
            cpp_err = self._count_errors(cpp_tree.root_node)
            if cpp_err < err_cnt:
                return cpp_tree, "C++", cpp_err

        return tree, lang, err_cnt

    def _is_preserved_context(self, node, lang: str) -> bool:
        parent = node.parent
        if parent is None:
            return False
        ptype = parent.type

        # Preserve function/method names in calls
        if ptype in ("call_expression", "call"):
            func_child = parent.child_by_field_name("function")
            if func_child is not None and func_child.id == node.id:
                return True

        # Preserve attribute / struct member names (obj.method, ptr->field)
        if ptype == "attribute":
            attr_child = parent.child_by_field_name("attribute")
            if attr_child is not None and attr_child.id == node.id:
                return True
        if ptype == "field_expression":
            field_child = parent.child_by_field_name("field")
            if field_child is not None and field_child.id == node.id:
                return True

        # Preserve function/method definition names and C++ member initializer field names
        if ptype in ("function_declarator", "field_initializer"):
            decl_child = parent.child_by_field_name("declarator")
            if decl_child is not None and decl_child.id == node.id:
                return True
            if ptype == "field_initializer" and parent.children and parent.children[0].id == node.id:
                return True
        if ptype == "function_definition" and lang == "Python":
            name_child = parent.child_by_field_name("name")
            if name_child is not None and name_child.id == node.id:
                return True

        # Preserve keyword-argument names (shell=True, verify=False, timeout=...)
        if ptype == "keyword_argument":
            kw_name = parent.child_by_field_name("name")
            if kw_name is not None and kw_name.id == node.id:
                return True

        # Preserve imports, C++ namespaces/scopes, and Python type annotations
        if ptype in (
            "import_statement", "import_from_statement", "dotted_name",
            "scoped_identifier", "qualified_identifier", "namespace_identifier",
            "template_function", "type", "generic_type", "class_definition",
        ):
            return True

        # Also preserve anything inside a qualified_identifier (e.g., content::BrowserContext)
        gp = parent.parent
        if gp is not None and gp.type in ("qualified_identifier", "scoped_identifier", "type"):
            return True

        return False

    def _is_sink(self, leaf_name: str, lang: str) -> bool:
        if lang == "Python":
            return leaf_name in PY_SINKS
        if leaf_name in C_CPP_SINKS:
            return True
        return bool(C_CPP_SINK_REGEX.search(leaf_name))

    def process(self, code: str, language: str) -> ASTResult:
        code_bytes = code.encode("utf-8", errors="replace")
        tree, eff_lang, err_cnt = self._parse_best(code_bytes, language)
        root = tree.root_node

        edits: List[Tuple[int, int, bytes]] = []
        orig_to_var: Dict[str, str] = {}
        var_to_orig: Dict[str, str] = {}

        branches = 0
        loops = 0
        ptr_ops = 0
        raw_sinks: List[Tuple[str, int]] = []

        stack = [root]
        while stack:
            node = stack.pop()
            ntype = node.type

            # 1. Strip comments while preserving newline count
            if ntype == "comment":
                comment_text = code_bytes[node.start_byte:node.end_byte]
                edits.append((node.start_byte, node.end_byte, b"\n" * comment_text.count(b"\n")))
                continue

            # 2. Structural metrics
            if ntype in BRANCH_NODES:
                branches += 1
            elif ntype in LOOP_NODES:
                loops += 1
            elif ntype in PTR_MEM_NODES:
                ptr_ops += 1

            # 3. Detect security sinks on call nodes
            if ntype in ("call_expression", "call"):
                fn_node = node.child_by_field_name("function")
                if fn_node is not None:
                    fn_text = code_bytes[fn_node.start_byte:fn_node.end_byte].decode("utf-8", errors="ignore")
                    leaf_name = re.split(r"[.:>-]+", fn_text.strip())[-1]
                    if leaf_name and self._is_sink(leaf_name, eff_lang):
                        raw_sinks.append((leaf_name, node.start_point[0] + 1))

            # 4. Normalize user-defined variable identifiers
            if ntype == "identifier":
                name = code_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
                if (
                    name
                    and name not in PRESERVED_IDENTIFIERS
                    and not self._is_sink(name, eff_lang)
                    and not name.isupper()  # preserve ALL_CAPS macros/constants
                    and not (len(name) > 1 and name[0].isupper() and any(c.islower() for c in name))  # preserve PascalCase types/classes
                    and not self._is_preserved_context(node, eff_lang)
                ):
                    if name not in orig_to_var:
                        token = f"VAR_{len(orig_to_var)}"
                        orig_to_var[name] = token
                        var_to_orig[token] = name
                    edits.append((node.start_byte, node.end_byte, orig_to_var[name].encode("utf-8")))

            for child in reversed(node.children):
                stack.append(child)

        edits.sort(key=lambda x: x[0], reverse=True)
        buf = bytearray(code_bytes)
        for start, end, repl in edits:
            buf[start:end] = repl

        rewritten = buf.decode("utf-8", errors="replace")

        # Compact blank lines & build sanitized_line -> original_line map
        orig_lines = rewritten.splitlines()
        cleaned_lines: List[str] = []
        line_map: Dict[int, int] = {}
        orig_to_san: Dict[int, int] = {}

        for orig_idx, line in enumerate(orig_lines, start=1):
            stripped = line.rstrip()
            if stripped.strip() == "":
                continue
            san_idx = len(cleaned_lines) + 1
            cleaned_lines.append(stripped)
            line_map[san_idx] = orig_idx
            orig_to_san[orig_idx] = san_idx

        sanitized_code = "\n".join(cleaned_lines)

        sinks_formatted = []
        seen_sinks = set()
        for s_name, o_line in raw_sinks:
            s_line = orig_to_san.get(o_line, o_line)
            tag = f"{s_name}@L{s_line}"
            if tag not in seen_sinks:
                seen_sinks.add(tag)
                sinks_formatted.append(tag)

        sinks_str = ",".join(sinks_formatted[:10]) if sinks_formatted else "none"
        ast_summary = (
            f"[AST] lang={eff_lang} | nloc={len(cleaned_lines)} | branches={branches} "
            f"| loops={loops} | ptr_ops={ptr_ops} | sinks={sinks_str}"
        )

        return ASTResult(
            sanitized_code=sanitized_code,
            ast_summary=ast_summary,
            symbol_map=var_to_orig,
            line_map=line_map,
            sinks_found=sinks_formatted,
            effective_language=eff_lang,
            parse_error=(err_cnt > 0),
            error_count=err_cnt,
        )