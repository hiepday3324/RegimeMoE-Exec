"""Compare selected local source definitions to released code supplied on stdin."""
import ast
import base64
from copy import deepcopy
import difflib
import hashlib
import json
from pathlib import Path
import re
import sys

from external_audit_io import EVIDENCE, RLTE, now, require, seal, sha


def find(module, name):
    selectors = name.split(".")
    node = module
    for label in selectors:
        choices = [part for part in node.body if isinstance(part, (ast.ClassDef, ast.FunctionDef)) and part.name == label]
        require(len(choices) == 1, f"Source definition missing or duplicated: {name}")
        node = choices[0]
    return node


def fingerprint(node):
    if sys.argv[1:] == ["implementation"]:
        node = deepcopy(node)
        for part in ast.walk(node):
            if isinstance(part, (ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(part, clean=False) is not None:
                del part.body[0]
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def main():
    info = json.load(sys.stdin)
    rel = info["path"]
    require(rel in ("simulation/agents.py", "simulation/market_gym.py", "rl_files/actor_critic.py",
                    "rl_files/runner.sh", "limit_order_book/limit_order_book.py")
            and re.fullmatch(r"[0-9a-f]{40}",info["commit"])
            and re.fullmatch(r"[0-9a-f]{40}",info["blob"]), "Unexpected upstream evidence.")
    local = RLTE / rel
    text = local.read_text(encoding="utf-8")
    results = {}
    if local.suffix == ".sh":
        release = base64.b64decode(info["script"]).decode("utf-8").replace("\r\n","\n")
        results["entire_script"] = dict(matches_normalized_line_endings=(release==text),
                                       upstream_sha256=hashlib.sha256(release.encode()).hexdigest())
    else:
        tree = ast.parse(text)
        for name, part in info["definitions"].items():
            body = base64.b64decode(part["text"]).decode("utf-8")
            release = ast.parse(body).body[0]
            current = find(tree, name)
            hexdigest = fingerprint(current)
            original = fingerprint(release)
            results[name] = dict(matches_python_ast=(hexdigest==original),
                                 upstream_lines=part["lines"], local_lines=[current.lineno,current.end_lineno],
                                 upstream_ast_sha256=original, local_ast_sha256=hexdigest)
            if sys.argv[1:] == ["diff"]:
                delta = list(difflib.unified_diff(ast.unparse(release).splitlines(),
                                                 ast.unparse(current).splitlines(), n=1))
                print(f"{name}\n" + "\n".join(delta[:60]), flush=True)
    if sys.argv[1:] == ["diff"]:
        return
    implementation = sys.argv[1:] == ["implementation"]
    detail = " Python docstrings were also excluded." if implementation else ""
    suffix = "_implementation" if implementation else ""
    return seal(EVIDENCE / f"upstream_{local.stem}{suffix}.json", dict(path=rel, pinned_upstream_commit=info["commit"],
          upstream_full_file_git_blob=info["blob"], local_file_sha256=sha(local), definitions=results,
          comparison="AST excluding source locations and comments for Python. Normalized line endings for shell." + detail,
          checked_at=now()))


if __name__ == "__main__":
    require(sys.dont_write_bytecode, "Use Python -B.")
    main()
