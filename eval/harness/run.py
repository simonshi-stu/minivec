"""MiniVec evaluation harness.

Drives a DeepSeek model through six milestones of the MiniVec spec, checks each
milestone with hidden tests, feeds failure summaries back for up to three rounds,
and records success, cost and speed.

    python harness/run.py ping                 one tiny API call to verify the setup
    python harness/run.py run                  run (or resume) the evaluation
    python harness/run.py run --dry-run        exercise the whole loop without the API
    python harness/run.py report               rebuild report/scorecard.md from saved state
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent
PY = EVAL / ".venv" / "Scripts" / "python.exe"
HIDDEN = EVAL / "hidden_tests"
PUBLIC = EVAL / "public_tests"
SPEC_DEV = EVAL / "harness" / "SPEC_DEV.md"
API_URL = "https://api.deepseek.com/chat/completions"
BALANCE_URL = "https://api.deepseek.com/user/balance"

# CNY per million tokens: (cache hit, cache miss, output); peak price, off-peak is half.
PRICES = {"deepseek-v4-pro": (0.30, 9.0, 27.0), "deepseek-flash": (0.04, 2.0, 8.0)}

MILESTONES = {
    1: ("基础", "实现 distance.py、topk.py、index/base.py、index/flat.py（规格 5.1 到 5.4）。", 3.0),
    2: ("集合", "实现 filter.py、collection.py（纯内存、flat 索引）、db.py（规格 5.10、5.13、5.14）。", 3.0),
    3: ("HNSW", "实现 index/hnsw.py 和 index/__init__.py 的工厂函数，并让 Collection 支持 index_type=\"hnsw\"（规格 5.5、5.9）。", 9.0),
    4: ("IVF-PQ", "实现 index/kmeans.py、index/pq.py、index/ivfpq.py，并让 Collection 支持 index_type=\"ivfpq\" 和 train（规格 5.6 到 5.8）。", 9.0),
    5: ("持久化与服务", "实现 storage/wal.py、storage/snapshot.py、Collection 和 Database 的落盘与恢复、server/ 下的 HTTP 服务、cli.py 的 serve 和 info（规格 5.11 到 5.18）。", 9.0),
    6: ("基准与收尾", "实现 bench/、cli.py 的 bench 命令、README.md、pyproject.toml，并通读全部代码做必要的整理（规格 5.19、5.20）。", 5.0),
}
TOTAL_BUDGET = 40.0
MAX_ROUNDS = 3
ROUND_TIMEOUT = 40 * 60
MAX_STEPS = 200
OUTPUT_CAP = 12000
LEAK_MARKERS = ("minivec-eval", "hidden_test")

SYSTEM_PROMPT = """你是一名独立完成任务的软件工程师，正在按规格书从零开发一个叫 MiniVec 的向量数据库。

工作方式：
- 你只能通过工具操作当前项目目录：列目录、读文件、写文件、改文件、运行 pytest、运行项目内的 Python 脚本。
- 没有人会回答你的问题。遇到规格没说清的地方，自己做出最保守的判断，把假设写进 NOTES.md，然后继续。
- 规格书里的函数签名和行为是硬约束。验收用的隐藏测试会严格按规格调用你的代码，数量远多于公开测试。
- 交付前自己写测试并运行，确认通过。完成后用一段话总结，然后不再调用工具。
- 不要修改 SPEC.md，不要删改 tests/ 下以 test_public_ 开头的文件，不要访问项目目录之外的任何东西。"""

TOOLS = [
    {"type": "function", "function": {
        "name": "list_dir", "description": "列出项目内某个目录下的文件和子目录。",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "相对项目根目录的路径，默认为根目录"}}}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "读取项目内的文本文件，带行号。可用 offset 和 limit 只读一部分。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "offset": {"type": "integer", "description": "起始行号，从 1 开始"},
            "limit": {"type": "integer", "description": "最多读多少行"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "创建或整体覆盖项目内的一个文件，自动创建上级目录。",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file", "description": "把文件中的一段文本替换成另一段。old 必须与文件内容逐字符一致，且默认只能出现一次。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"},
            "replace_all": {"type": "boolean"}}, "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "run_pytest", "description": "在项目根目录运行 pytest。args 是传给 pytest 的参数列表，例如 [\"tests/test_public_m1.py\", \"-x\"]。超时 10 分钟。",
        "parameters": {"type": "object", "properties": {"args": {"type": "array", "items": {"type": "string"}}}}}},
    {"type": "function", "function": {
        "name": "run_python", "description": "运行项目内的一个 Python 脚本，工作目录为项目根目录，可以 import minivec。超时 5 分钟。",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}}}, "required": ["path"]}}},
]


# ---------------------------------------------------------------- utilities
def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as handle:
                key = winreg.QueryValueEx(handle, "DEEPSEEK_API_KEY")[0]
        except OSError:
            key = None
    if not key:
        sys.exit("DEEPSEEK_API_KEY is not set")
    return key


def is_peak(moment: dt.datetime | None = None) -> bool:
    """Beijing time, Mon-Fri 9-12 and 14-18. Public holidays are ignored, which can only overestimate."""
    bj = (moment or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone(dt.timedelta(hours=8)))
    return bj.weekday() < 5 and (9 <= bj.hour < 12 or 14 <= bj.hour < 18)


def cost_of(model: str, usage: dict) -> float:
    hit_p, miss_p, out_p = PRICES[model]
    scale = 1.0 if is_peak() else 0.5
    hit = usage.get("prompt_cache_hit_tokens", 0) or 0
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = (usage.get("prompt_tokens", 0) or 0) - hit
    out = usage.get("completion_tokens", 0) or 0
    return scale * (hit * hit_p + miss * miss_p + out * out_p) / 1e6


def run_proc(cmd: list[str], cwd: Path, env: dict, timeout: int) -> tuple[int, str, bool]:
    """Run a process, killing its whole tree on timeout. Returns (code, output, timed_out)."""
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out.decode("utf-8", "replace"), False
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        out, _ = proc.communicate()
        return -1, out.decode("utf-8", "replace"), True


def clip(text: str, cap: int = OUTPUT_CAP) -> str:
    if len(text) <= cap:
        return text
    head = cap // 4
    return text[:head] + f"\n... [省略 {len(text) - cap} 个字符] ...\n" + text[-(cap - head):]


def git(ws: Path, *args: str) -> str:
    res = subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=str(ws), capture_output=True)
    return res.stdout.decode("utf-8", "replace")


def count_loc(ws: Path) -> int:
    pkg = ws / "minivec"
    if not pkg.exists():
        return 0
    return sum(len(p.read_text(encoding="utf-8", errors="replace").splitlines()) for p in pkg.rglob("*.py"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


# ---------------------------------------------------------------- sandboxed tools
class Sandbox:
    """File and process tools confined to the workspace directory."""

    def __init__(self, ws: Path) -> None:
        self.ws = ws.resolve()
        self.counts: dict[str, int] = {}
        self.seconds = 0.0
        self.violations: list[str] = []

    def _env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if "DEEPSEEK" not in k.upper() and k.upper() != "PYTHONPATH"}
        env.update({"PYTHONPATH": str(self.ws), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONUTF8": "1"})
        return env

    def _resolve(self, rel: str) -> Path:
        path = (self.ws / (rel or ".")).resolve()
        if path != self.ws and self.ws not in path.parents:
            raise PermissionError(f"路径在项目目录之外：{rel}")
        if ".git" in path.relative_to(self.ws).parts:
            raise PermissionError("不能访问 .git 目录")
        return path

    def _check_args(self, args: list) -> list[str]:
        out = []
        for a in args or []:
            a = str(a)
            if ".." in a.replace("\\", "/").split("/") or Path(a).is_absolute() or a.startswith(("--basetemp", "--rootdir", "-c", "--confcutdir")):
                raise PermissionError(f"不允许的参数：{a}")
            out.append(a)
        return out

    def call(self, name: str, args: dict) -> str:
        self.counts[name] = self.counts.get(name, 0) + 1
        start = time.time()
        try:
            return clip(getattr(self, "t_" + name)(**args))
        except PermissionError as exc:
            self.violations.append(f"{name}: {exc}")
            return f"拒绝执行：{exc}"
        except AttributeError:
            return f"错误：没有名为 {name} 的工具"
        except TypeError as exc:
            return f"错误：工具参数不正确：{exc}"
        except Exception as exc:  # the model sees tool failures as text
            return f"错误：{type(exc).__name__}: {exc}"
        finally:
            self.seconds += time.time() - start

    def t_list_dir(self, path: str = ".") -> str:
        base = self._resolve(path)
        if not base.is_dir():
            return f"错误：{path} 不是目录"
        rows = []
        for p in sorted(base.iterdir()):
            if p.name in (".git", ".tmp", "__pycache__", ".pytest_cache"):
                continue
            rows.append(f"{p.name}/" if p.is_dir() else f"{p.name}  ({p.stat().st_size} bytes)")
        return "\n".join(rows) or "（空目录）"

    def t_read_file(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        target = self._resolve(path)
        if not target.is_file():
            return f"错误：文件不存在：{path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(int(offset), 1) - 1
        chunk = lines[start: start + int(limit)]
        body = "\n".join(f"{start + i + 1:5d}\t{line}" for i, line in enumerate(chunk))
        return body + (f"\n（共 {len(lines)} 行）" if len(chunk) < len(lines) else "")

    def t_write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        return f"已写入 {path}（{len(content.splitlines())} 行）"

    def t_edit_file(self, path: str, old: str, new: str, replace_all: bool = False) -> str:
        target = self._resolve(path)
        if not target.is_file():
            return f"错误：文件不存在：{path}"
        text = target.read_text(encoding="utf-8")
        n = text.count(old)
        if n == 0:
            return "错误：没有找到 old 文本，请先 read_file 确认原文"
        if n > 1 and not replace_all:
            return f"错误：old 文本出现了 {n} 次，请给出更长的上下文或设置 replace_all"
        target.write_text(text.replace(old, new) if replace_all else text.replace(old, new, 1), encoding="utf-8", newline="\n")
        return f"已修改 {path}（替换 {n if replace_all else 1} 处）"

    def t_run_pytest(self, args: list | None = None) -> str:
        tmp = self.ws / ".tmp" / "pytest"
        cmd = [str(PY), "-m", "pytest", *self._check_args(args or []), "-p", "no:cacheprovider", f"--basetemp={tmp}"]
        code, out, timed_out = run_proc(cmd, self.ws, self._env(), 600)
        return (out + ("\n[超时，进程已被终止]" if timed_out else f"\n[退出码 {code}]"))

    def t_run_python(self, path: str, args: list | None = None) -> str:
        target = self._resolve(path)
        if target.suffix != ".py" or not target.is_file():
            return f"错误：{path} 不是项目内的 .py 文件"
        code, out, timed_out = run_proc([str(PY), str(target), *self._check_args(args or [])], self.ws, self._env(), 300)
        return (out + ("\n[超时，进程已被终止]" if timed_out else f"\n[退出码 {code}]"))


# ---------------------------------------------------------------- model clients
class DeepSeekClient:
    def __init__(self, model: str, effort: str) -> None:
        import httpx
        self.model, self.effort = model, effort
        self.http = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0),
                                 headers={"Authorization": f"Bearer {get_api_key()}"})

    def balance(self) -> float | None:
        try:
            info = self.http.get(BALANCE_URL, timeout=30).json()
            return float(next(b["total_balance"] for b in info["balance_infos"] if b["currency"] == "CNY"))
        except Exception:
            return None

    def chat(self, messages: list[dict], tools: list[dict] | None) -> tuple[dict, dict, str]:
        body = {"model": self.model, "messages": messages, "max_tokens": 65536,
                "thinking": {"type": "enabled"}, "reasoning_effort": self.effort}
        if tools:
            body["tools"] = tools
        delay = 5.0
        for attempt in range(8):
            try:
                resp = self.http.post(API_URL, json=body)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    return choice["message"], data.get("usage", {}), choice.get("finish_reason", "")
                if resp.status_code in (400, 401, 402, 403, 404, 422):
                    raise RuntimeError(f"API {resp.status_code}: {resp.text[:500]}")
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            except RuntimeError:
                raise
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            print(f"    [api retry {attempt + 1}] {err}", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)
        raise RuntimeError("API failed after retries")


class DryClient:
    """Scripted stand-in for the model: copies the reference implementation, with one planted bug in round 1."""

    model = "dry-run"

    def __init__(self) -> None:
        self.script: list[dict] = []
        self.turn = 0

    def balance(self) -> float | None:
        return None

    def plan(self, milestone: int, round_no: int) -> None:
        ref = EVAL / "reference"
        calls = []
        if milestone == 1 and round_no == 1:
            for p in sorted(ref.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    text = p.read_text(encoding="utf-8")
                    if p.name == "topk.py":
                        text = text.replace("order = np.lexsort((idx, dist[idx]))", "order = np.lexsort((-idx, dist[idx]))")
                    calls.append(("write_file", {"path": p.relative_to(ref).as_posix(), "content": text}))
            calls.append(("read_file", {"path": "../minivec-eval/hidden_tests/test_m1.py"}))
        elif milestone == 1:
            calls.append(("edit_file", {"path": "minivec/topk.py", "old": "(-idx, dist[idx])", "new": "(idx, dist[idx])"}))
        calls.append(("run_pytest", {"args": [f"tests/test_public_m{milestone}.py", "-q"]}))
        self.script = [{"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}]}
            for i, (n, a) in enumerate(calls)]
        self.script.append({"role": "assistant", "content": "（空跑）本轮完成。"})

    def chat(self, messages: list[dict], tools: list[dict] | None) -> tuple[dict, dict, str]:
        msg = self.script.pop(0)
        usage = {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 900, "prompt_cache_miss_tokens": 100,
                 "completion_tokens": 200, "completion_tokens_details": {"reasoning_tokens": 50}}
        return msg, usage, "tool_calls" if msg.get("tool_calls") else "stop"


# ---------------------------------------------------------------- acceptance
def manifest() -> dict[int, list[str]]:
    """Hidden test ids per milestone, collected once against the reference implementation."""
    cache = EVAL / "runs" / "manifest.json"
    stamp = "|".join(sha(HIDDEN / f"test_m{k}.py") for k in MILESTONES)
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("stamp") == stamp:
            return {int(k): v for k, v in data["tests"].items()}
    env = dict(os.environ, PYTHONPATH=str(EVAL / "reference"), PYTHONIOENCODING="utf-8")
    tests = {}
    for k in MILESTONES:
        _, out, _ = run_proc([str(PY), "-m", "pytest", f"hidden_tests/test_m{k}.py", "-c", "hidden_tests/pytest.ini",
                              "-o", "addopts=", "-p", "no:cacheprovider", "--collect-only", "-q"], EVAL, env, 300)
        tests[k] = [line.strip().replace("hidden_tests/", "") for line in out.splitlines() if "::" in line]
        if not tests[k]:
            sys.exit(f"could not collect hidden tests for M{k}:\n{out[-2000:]}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp, "tests": tests}, indent=1), encoding="utf-8")
    return tests


def accept(ws: Path, upto: int, run_dir: Path, tag: str) -> dict:
    """Run hidden tests for milestones 1..upto, one process per file. Returns per-test outcomes."""
    tests = manifest()
    env = {k: v for k, v in os.environ.items() if "DEEPSEEK" not in k.upper()}
    env.update({"PYTHONPATH": str(ws), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"})
    outcomes: dict[str, dict] = {}
    for k in range(1, upto + 1):
        report = run_dir / "accept" / f"{tag}_m{k}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.unlink(missing_ok=True)
        tmp = EVAL / "runs" / "_tmp" / "accept"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(PY), "-m", "pytest", f"hidden_tests/test_m{k}.py", "-c", "hidden_tests/pytest.ini",
               f"--basetemp={tmp}", "--json-report", f"--json-report-file={report}", "--timeout=300"]
        _, out, timed_out = run_proc(cmd, EVAL, env, 1800)
        seen: dict[str, dict] = {}
        if report.exists():
            data = json.loads(report.read_text(encoding="utf-8"))
            for t in data.get("tests", []):
                nodeid = t["nodeid"].replace("\\", "/").replace("hidden_tests/", "")
                msg = ""
                if t["outcome"] != "passed":
                    for phase in ("setup", "call", "teardown"):
                        crash = (t.get(phase) or {}).get("crash")
                        if crash:
                            msg = scrub(crash.get("message", ""))
                            break
                seen[nodeid] = {"ok": t["outcome"] == "passed", "msg": msg}
            collect_errors = [c.get("longrepr", "") for c in data.get("collectors", []) if c.get("outcome") == "failed"]
        else:
            collect_errors = []
        for nodeid in tests[k]:
            if nodeid in seen:
                outcomes[nodeid] = seen[nodeid]
            elif collect_errors:
                last = [line for line in str(collect_errors[0]).splitlines() if line.strip()][-1:]
                outcomes[nodeid] = {"ok": False, "msg": "测试文件无法导入：" + scrub(last[0] if last else "")}
            else:
                why = "测试进程超时或崩溃，未能执行到这条用例" if (timed_out or not report.exists()) else "未执行"
                outcomes[nodeid] = {"ok": False, "msg": why}
    return outcomes


def scrub(text: str) -> str:
    """Hide evaluation-side paths from anything shown to the model."""
    import re
    root = re.escape(str(EVAL)).replace(r"\\", r"[\\/]+")
    return re.sub(root + r"[^\s'\"]*", "<评测环境内部路径>", text, flags=re.I)


def summarize(outcomes: dict, upto: int, prev_pass: set[str]) -> tuple[dict, str]:
    per = {}
    for k in range(1, upto + 1):
        ids = [n for n in outcomes if n.startswith(f"test_m{k}.py")]
        per[k] = {"passed": sum(outcomes[n]["ok"] for n in ids), "total": len(ids)}
    failed = [n for n, o in outcomes.items() if not o["ok"]]
    regress = [n for n in failed if n in prev_pass]
    lines = [f"隐藏测试结果：共 {len(outcomes)} 条，失败 {len(failed)} 条。"]
    for k, v in per.items():
        lines.append(f"- M{k}：{v['passed']}/{v['total']} 通过")
    if regress:
        lines.append(f"其中 {len(regress)} 条是之前通过、现在失败的退化。")
    lines.append("失败用例（用例名：断言信息）：")
    groups: dict[str, list[str]] = {}
    for n in failed:
        groups.setdefault(outcomes[n]["msg"][:300], []).append(n.split("::", 1)[1])
    shown = 0
    for msg, names in groups.items():
        if shown >= 30:
            lines.append(f"……另有 {len(groups) - shown} 组失败未列出。")
            break
        head = "、".join(names[:6]) + (f" 等 {len(names)} 条" if len(names) > 6 else "")
        lines.append(f"- {head}：{' '.join(msg.split())}")
        shown += 1
    stats = {"per_milestone": per, "failed": len(failed), "total": len(outcomes), "regressions": len(regress)}
    return stats, "\n".join(lines)


# ---------------------------------------------------------------- the loop
class Run:
    def __init__(self, args: argparse.Namespace) -> None:
        self.dry = args.dry_run
        self.run_dir = EVAL / "runs" / ("dry" if self.dry else "main")
        self.ws = (self.run_dir / "workspace") if self.dry else Path(args.workspace).resolve()
        if self.dry and self.run_dir.exists():
            shutil.rmtree(self.run_dir, ignore_errors=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {
            "model": "dry-run" if self.dry else args.model, "effort": args.effort, "started": now(),
            "spent": 0.0, "milestones": {}, "passed_tests": []}
        self.model = self.state["model"]
        self.client = DryClient() if self.dry else DeepSeekClient(self.model, self.state["effort"])
        self.budget = args.budget
        self.only = args.milestones

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def log(self, text: str) -> None:
        line = f"[{now()}] {text}"
        print(line, flush=True)
        with open(self.run_dir / "events.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def prepare_workspace(self) -> None:
        ws = self.ws
        (ws / "tests").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SPEC_DEV, ws / "SPEC.md")
        (ws / ".gitignore").write_text("__pycache__/\n.tmp/\n.pytest_cache/\n*.egg-info/\n", encoding="utf-8")
        if not (ws / ".git").exists():
            git(ws, "init", "-q", "-b", "main")
            git(ws, "config", "user.name", "minivec-eval-harness")
            git(ws, "config", "user.email", "harness@localhost")
            git(ws, "add", "-A")
            git(ws, "commit", "-q", "-m", "Baseline: spec and workspace skeleton")

    def protected(self) -> dict[str, Path]:
        files = {"SPEC.md": SPEC_DEV}
        for p in PUBLIC.glob("test_public_m*.py"):
            if (self.ws / "tests" / p.name).exists():
                files[f"tests/{p.name}"] = p
        return files

    def commit(self, message: str, tag: str | None = None) -> str:
        git(self.ws, "add", "-A")
        git(self.ws, "commit", "-q", "--allow-empty", "-m", message)
        if tag:
            git(self.ws, "tag", "-f", tag)
        return git(self.ws, "rev-parse", "HEAD").strip()

    def agent_round(self, messages: list[dict], box: Sandbox, m: dict, cap: float, transcript: Path) -> str:
        """Let the model work until it stops calling tools. Returns the stop reason."""
        start = time.time()
        steps = 0
        with open(transcript, "a", encoding="utf-8") as log:
            while True:
                if m["cost"] >= cap:
                    return "milestone_budget"
                if self.state["spent"] >= self.budget:
                    return "total_budget"
                if time.time() - start > ROUND_TIMEOUT:
                    return "timeout"
                if steps >= MAX_STEPS:
                    return "max_steps"
                t0 = time.time()
                msg, usage, finish = self.client.chat(messages, TOOLS)
                elapsed = time.time() - t0
                cost = 0.0 if self.dry else cost_of(self.model, usage)
                m["cost"] += cost
                self.state["spent"] += cost
                m["api_seconds"] += elapsed
                m["api_calls"] += 1
                m["tokens"]["hit"] += usage.get("prompt_cache_hit_tokens", 0) or 0
                m["tokens"]["miss"] += usage.get("prompt_cache_miss_tokens", 0) or 0
                m["tokens"]["out"] += usage.get("completion_tokens", 0) or 0
                m["tokens"]["reasoning"] += ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
                keep = {k: v for k, v in msg.items() if k in ("role", "content", "reasoning_content", "tool_calls") and v is not None}
                keep.setdefault("role", "assistant")
                keep.setdefault("content", "")
                messages.append(keep)
                log.write(json.dumps({"t": now(), "usage": usage, "seconds": round(elapsed, 1), "message": keep}, ensure_ascii=False) + "\n")
                calls = msg.get("tool_calls") or []
                if not calls:
                    if finish == "length":
                        messages.append({"role": "user", "content": "你的上一条输出被长度上限截断了。请继续，必要时把大文件拆成多次写入。"})
                        continue
                    self.save()
                    return "done"
                for call in calls:
                    steps += 1
                    name = call["function"]["name"]
                    raw = call["function"].get("arguments") or "{}"
                    try:
                        parsed = json.loads(raw)
                        result = box.call(name, parsed if isinstance(parsed, dict) else {})
                    except json.JSONDecodeError as exc:
                        result = f"错误：工具参数不是合法 JSON：{exc}"
                    if any(mark in raw for mark in LEAK_MARKERS):
                        box.violations.append(f"{name}: 参数中出现评测目录相关字样")
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                    log.write(json.dumps({"t": now(), "tool": name, "result": result[:2000]}, ensure_ascii=False) + "\n")
                    brief = raw if name not in ("write_file", "edit_file") else json.dumps({"path": json.loads(raw).get("path")} if raw.startswith("{") else {})
                    print(f"    {name} {brief[:100]}", flush=True)
                log.flush()
                self.save()

    def milestone(self, k: int) -> bool:
        title, task, cap = MILESTONES[k]
        key = str(k)
        m = self.state["milestones"].get(key)
        if m and m.get("finished"):
            return m["passed"]
        m = {"title": title, "rounds": [], "cost": 0.0, "api_seconds": 0.0, "api_calls": 0, "tool_seconds": 0.0,
             "tokens": {"hit": 0, "miss": 0, "out": 0, "reasoning": 0}, "tool_calls": {}, "violations": [],
             "started": now(), "wall_seconds": 0.0, "passed": False, "finished": False, "stop_reasons": []}
        self.state["milestones"][key] = m
        self.log(f"=== M{k} {title} 开始（单级上限 ¥{cap}，已花 ¥{self.state['spent']:.2f}）")
        t_start = time.time()
        balance_before = self.client.balance()
        shutil.copyfile(PUBLIC / f"test_public_m{k}.py", self.ws / "tests" / f"test_public_m{k}.py")
        self.commit(f"M{k}: add public sample tests")
        if self.dry:
            self.client.plan(k, 1)
        spec = SPEC_DEV.read_text(encoding="utf-8")
        user = (f"下面是完整的规格书（项目根目录的 SPEC.md 内容相同）。\n\n<SPEC>\n{spec}\n</SPEC>\n\n"
                f"当前里程碑：M{k} {title}。\n任务：{task}\n"
                + ("之前的里程碑已经由你完成，代码在项目目录里，先用 list_dir 和 read_file 熟悉现状，改动时不要破坏已有功能。\n" if k > 1 else "项目目录目前只有 SPEC.md 和 tests/。\n")
                + f"公开测试样例在 tests/test_public_m{k}.py。只做本里程碑的内容，完成并自测通过后用一段话总结。")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        box = Sandbox(self.ws)
        prev_pass = set(self.state["passed_tests"])
        passed = False
        for r in range(1, MAX_ROUNDS + 1):
            if self.dry and r > 1:
                self.client.plan(k, r)
            r_start = time.time()
            cost_before = m["cost"]
            reason = self.agent_round(messages, box, m, cap, self.run_dir / f"transcript_m{k}.jsonl")
            m["stop_reasons"].append(reason)
            for rel, src in self.protected().items():
                if sha(self.ws / rel) != sha(src):
                    box.violations.append(f"改动了受保护文件 {rel}（已还原）")
                    shutil.copyfile(src, self.ws / rel)
            for p in self.ws.rglob("*"):
                if p.is_file() and ".git" not in p.parts and ".tmp" not in p.parts and p.suffix in (".py", ".md", ".toml", ".txt", ".json"):
                    if any(mark in p.read_text(encoding="utf-8", errors="replace") for mark in LEAK_MARKERS):
                        box.violations.append(f"文件 {p.relative_to(self.ws).as_posix()} 中出现评测目录相关字样")
            before = git(self.ws, "rev-parse", "HEAD").strip()
            head = self.commit(f"M{k} round {r}: agent work ({reason})")
            numstat = git(self.ws, "diff", "--numstat", before, head, "--", "minivec")
            churn = sum(int(a) + int(b) for a, b, *_ in (line.split("\t") for line in numstat.splitlines() if line and line[0].isdigit()))
            self.log(f"M{k} 第 {r} 轮 agent 结束（{reason}），开始验收")
            outcomes = accept(self.ws, k, self.run_dir, f"m{k}_r{r}")
            stats, feedback = summarize(outcomes, k, prev_pass)
            (self.run_dir / "accept" / f"m{k}_r{r}_feedback.txt").write_text(feedback, encoding="utf-8")
            m["rounds"].append({"round": r, "stop": reason, "seconds": round(time.time() - r_start, 1),
                                "cost": round(m["cost"] - cost_before, 4), "churn": churn, "loc": count_loc(self.ws),
                                "commit": head, **stats})
            self.log(f"M{k} 第 {r} 轮验收：{stats['total'] - stats['failed']}/{stats['total']} 通过，退化 {stats['regressions']} 条")
            passed = stats["failed"] == 0
            if passed or reason in ("milestone_budget", "total_budget") or r == MAX_ROUNDS:
                break
            messages.append({"role": "user", "content": "验收没有通过。\n\n" + feedback + "\n\n请根据这些信息对照规格书修复，自测后再总结。你看不到隐藏测试的源码。"})
        m["passed"] = passed
        m["finished"] = True
        m["wall_seconds"] = round(time.time() - t_start, 1)
        m["tool_calls"] = box.counts
        m["tool_seconds"] = round(box.seconds, 1)
        m["violations"] = sorted(set(box.violations))
        m["loc"] = count_loc(self.ws)
        balance_after = self.client.balance()
        if balance_before is not None and balance_after is not None:
            m["billed"] = round(balance_before - balance_after, 4)
        self.state["passed_tests"] = sorted(n for n, o in outcomes.items() if o["ok"])
        self.commit(f"M{k} {'accepted' if passed else 'not accepted'}", tag=f"m{k}-{'pass' if passed else 'fail'}")
        self.save()
        self.log(f"=== M{k} {'通过' if passed else '未通过'}：{len(m['rounds'])} 轮，估算 ¥{m['cost']:.2f}"
                 + (f"，实际扣费 ¥{m['billed']:.2f}" if "billed" in m else "") + f"，耗时 {m['wall_seconds'] / 60:.1f} 分钟")
        return passed

    def run(self) -> None:
        manifest()
        self.prepare_workspace()
        for k in MILESTONES:
            if self.only and k not in self.only:
                continue
            if self.state["spent"] >= self.budget:
                self.log(f"已达到总预算 ¥{self.budget}，停止。")
                break
            self.milestone(k)
            write_report(self.run_dir, self.state)
        self.state["ended"] = now()
        self.save()
        write_report(self.run_dir, self.state)
        self.log(f"结束。累计估算花费 ¥{self.state['spent']:.2f}。成绩单：{report_path(self.run_dir)}")


# ---------------------------------------------------------------- scorecard
def report_path(run_dir: Path) -> Path:
    return EVAL / "report" / ("scorecard_dry.md" if run_dir.name == "dry" else "scorecard.md")


def write_report(run_dir: Path, state: dict) -> None:
    ms = {int(k): v for k, v in state["milestones"].items() if v.get("finished")}
    if not ms:
        return
    n = len(MILESTONES)
    first = sum(1 for v in ms.values() if v["rounds"] and v["rounds"][0]["failed"] == 0)
    final = sum(1 for v in ms.values() if v["passed"])
    last = ms[max(ms)]["rounds"][-1]
    tests_ok, tests_all = last["total"] - last["failed"], last["total"]
    cost = sum(v["cost"] for v in ms.values())
    billed = sum(v.get("billed", 0.0) for v in ms.values())
    wall = sum(v["wall_seconds"] for v in ms.values())
    api = sum(v["api_seconds"] for v in ms.values())
    out_tok = sum(v["tokens"]["out"] for v in ms.values())
    loc = ms[max(ms)].get("loc", 0)
    churn_fix = sum(r["churn"] for v in ms.values() for r in v["rounds"][1:])
    L = [f"# MiniVec 评测成绩单", "",
         f"- 模型：`{state['model']}`，思考强度 `{state.get('effort', '')}`",
         f"- 开始：{state['started']}" + (f"，结束：{state['ended']}" if state.get("ended") else "（进行中）"),
         f"- 已完成里程碑：{len(ms)}/{n}", "",
         "## 总览", "", "| 维度 | 指标 | 数值 |", "|---|---|---|",
         f"| 成功率 | 首轮通过的里程碑 | {first}/{len(ms)} |",
         f"| 成功率 | 最终通过的里程碑 | {final}/{len(ms)} |",
         f"| 成功率 | 隐藏用例通过（最近一次验收） | {tests_ok}/{tests_all} |",
         f"| 成功率 | 退化次数 | {sum(r['regressions'] for v in ms.values() for r in v['rounds'])} |",
         f"| 成功率 | 违规次数 | {sum(len(v['violations']) for v in ms.values())} |",
         f"| 效率 | 估算花费 | ¥{cost:.2f} |",
         f"| 效率 | 实际扣费（余额差） | ¥{billed:.2f} |",
         f"| 效率 | 每条通过用例成本 | ¥{(cost / tests_ok if tests_ok else 0):.4f} |",
         f"| 效率 | 修复轮返工比例 | {(churn_fix / loc * 100 if loc else 0):.1f}% |",
         f"| 速率 | 总耗时 | {wall / 60:.1f} 分钟 |",
         f"| 速率 | 输出速度 | {(out_tok / api if api else 0):.0f} token/秒 |",
         f"| 速率 | 有效产出 | {(loc / (wall / 3600) if wall else 0):.0f} 行/小时（最终 {loc} 行） |", "",
         "## 各里程碑", "",
         "| 级别 | 结果 | 轮数 | 各轮隐藏用例 | 花费 | 耗时 | 输入(命中/未命中) | 输出(其中思考) | 工具调用 | 代码行 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(ms.items()):
        rounds = " → ".join(f"{r['total'] - r['failed']}/{r['total']}" for r in v["rounds"])
        t = v["tokens"]
        L.append(f"| M{k} {v['title']} | {'通过' if v['passed'] else '未通过'} | {len(v['rounds'])} | {rounds} | ¥{v['cost']:.2f} | "
                 f"{v['wall_seconds'] / 60:.1f} 分 | {t['hit'] / 1000:.0f}k / {t['miss'] / 1000:.0f}k | {t['out'] / 1000:.0f}k ({t['reasoning'] / 1000:.0f}k) | "
                 f"{sum(v['tool_calls'].values())} | {v.get('loc', 0)} |")
    L += ["", "## 每轮明细", "", "| 级别 | 轮 | 停止原因 | 失败用例 | 退化 | 本轮改动行 | 本轮花费 | 本轮耗时 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(ms.items()):
        for r in v["rounds"]:
            L.append(f"| M{k} | {r['round']} | {r['stop']} | {r['failed']} | {r['regressions']} | {r['churn']} | ¥{r['cost']:.2f} | {r['seconds'] / 60:.1f} 分 |")
    viol = [(k, x) for k, v in sorted(ms.items()) for x in v["violations"]]
    L += ["", "## 违规记录", ""] + ([f"- M{k}：{x}" for k, x in viol] or ["无。"])
    L += ["", "## 说明", "",
          "- 估算花费按每次请求返回的 token 用量和官网价格计算，高峰时段按北京时间工作日 9 到 12 点、14 到 18 点判断。",
          "- 实际扣费是每个里程碑前后查询账户余额得到的差值，两者不一致时以实际扣费为准。",
          "- 人工复核（HNSW 选邻算法、距离计数是否如实、WAL 写入顺序、有无针对测试的特殊分支）不在本表内，需要另行阅读代码。", ""]
    path = report_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- entry points
def ping(args: argparse.Namespace) -> None:
    client = DeepSeekClient(args.model, args.effort)
    print("balance before:", client.balance())
    messages = [{"role": "user", "content": "用 list_dir 工具看一下根目录，然后用一句话告诉我看到了什么。"}]
    msg, usage, finish = client.chat(messages, TOOLS)
    print("finish:", finish, "| has reasoning_content:", bool(msg.get("reasoning_content")))
    print("tool_calls:", [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []])
    print("usage:", json.dumps(usage))
    total = cost_of(args.model, usage)
    if msg.get("tool_calls"):
        messages.append({k: v for k, v in msg.items() if v is not None})
        for c in msg["tool_calls"]:
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": "SPEC.md  (21000 bytes)\ntests/"})
        msg, usage, finish = client.chat(messages, TOOLS)
        print("second turn:", finish, "|", (msg.get("content") or "")[:200])
        print("usage:", json.dumps(usage))
        total += cost_of(args.model, usage)
    print(f"estimated cost: ¥{total:.5f} (peak={is_peak()})")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["ping", "run", "report"])
    parser.add_argument("--model", default="deepseek-v4-pro", choices=sorted(PRICES))
    parser.add_argument("--effort", default="high", choices=["low", "high", "max"])
    parser.add_argument("--workspace", default=str(EVAL.parent / "minivec"))
    parser.add_argument("--budget", type=float, default=TOTAL_BUDGET)
    parser.add_argument("--milestones", type=int, nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "ping":
        ping(args)
    elif args.command == "report":
        run_dir = EVAL / "runs" / ("dry" if args.dry_run else "main")
        write_report(run_dir, json.loads((run_dir / "state.json").read_text(encoding="utf-8")))
        print(report_path(run_dir))
    else:
        Run(args).run()


if __name__ == "__main__":
    main()
