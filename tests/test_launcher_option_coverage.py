"""The launcher's Configure form against infernix-serve's option table.

Every option infernix-serve accepts has a control in the form
(apps/launcher/web/src/pages/configure/options.ts) or is one the launcher sets itself
(LAUNCHER_FLAGS there); the form names no option the server lacks; and a control is a switch
exactly where the server's option takes no value, a list exactly where it may be repeated. Two
options the server refuses together clear each other. An option added to the server without a control
fails here, so the launcher keeps offering everything the server can do.

The form's limits, list values and defaults are repeated in fixtures/launcher_option_limits.json: this
test holds the form to it, test_option_matrix.cpp the server.

The scrape is by TEXT, so it only sees a row written the way the regex expects: the server's
tables are `ServeOptionArity{"--flag", ...}` rows in src/serve/serve_options.cpp and
`product::ConfigOption{"--flag", ...}` rows in the image lane's own table in
src/serve/image_serve_options.cpp. Five options were invisible to this gate for exactly that
reason (they were spelled `product::ConfigOption{...}` in serve_options.cpp, where that name is
an alias of ServeOptionArity - serve_options.cpp:36 - so the behaviour was right and the row was
unreadable), so the scrape is no longer trusted on its own: for each table, every `--flag` literal
inside that table's own braces is read structurally and must appear in the scraped result, and
each scraped row is checked by its own test (`test_option_row_is_covered`, one per row) instead of
only by a set difference over the whole table. A row the regexes stop matching is now a red test,
not a green run over a shrunken table.

Run with pytest, or directly: python tests/test_launcher_option_coverage.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:  # pytest gives the per-row cases their own names; the direct runner below needs no pytest.
    import pytest
except ModuleNotFoundError:
    pytest = None

ROOT = Path(__file__).resolve().parent.parent
SERVE_OPTIONS = ROOT / "src" / "serve" / "serve_options.cpp"
IMAGE_SERVE_OPTIONS = ROOT / "src" / "serve" / "image_serve_options.cpp"
FORM_OPTIONS = ROOT / "apps" / "launcher" / "web" / "src" / "pages" / "configure" / "options.ts"
FORM_ARGS = ROOT / "apps" / "launcher" / "web" / "src" / "lib" / "args.ts"
LIMITS = ROOT / "tests" / "fixtures" / "launcher_option_limits.json"
LAUNCHER = ROOT / "src" / "launcher" / "launcher.cpp"


def _kind(takes_value: str | None, repeatable: str | None) -> str:
    return "switch" if takes_value == "false" else "repeatable" if repeatable == "true" else "value"


def _scrape(text: str, row_re: str) -> dict[str, str]:
    """Flag -> kind for every row the regex reads anywhere in the file. The server's rows live in
    two tables in one file (the upstream table and the lane's five, merged at
    serve_options.cpp:205), so the file is scanned whole and the per-table census below is what
    proves the scan missed nothing."""
    return {match.group(1): _kind(match.group(2), match.group(3))
            for match in re.finditer(row_re, text)}


def _require_table_census(text: str, opener: str, table: dict[str, str], row_re: str, expect: int) -> None:
    """Every --flag literal inside one table's own braces must be in the scraped result.

    This is the check the old `len(table) > 100` could not make: a row written in a spelling the
    regex does not read left the table silently, the count stayed high, and the gate certified a
    shrunken table. That is exactly how the five --image-* options were invisible until commit
    fef8a9d3c re-spelled them.
    """
    start = text.index(opener)
    end = text.index("};", start)
    region = text[start:end]
    assert region.count("ServeOptionArity{") + region.count("ConfigOption{") >= expect, (
        f"{opener}: the table was not found (only {len(region)} lines of text)"
    )
    missed = sorted(set(re.findall(r'"(--[a-z0-9-]+)"', region)) - set(table))
    assert not missed, (
        f"{opener}: {len(missed)} row(s) of the table are not scraped by the gate's regex, so the "
        f"gate is blind to them and would certify a table without them: {missed}. Give them the "
        f"spelling the regex reads ({row_re}) or teach the regex this one."
    )


def serve_options() -> dict[str, str]:
    """Flag -> "switch", "value" or "repeatable", from the server's ServeOptionArity tables
    ({flag}, {flag, takes a value} or {flag, takes a value, repeatable})."""
    row_re = r'ServeOptionArity\{"(--[a-z0-9-]+)"(?:,\s*(true|false))?(?:,\s*(true|false))?\}'
    text = SERVE_OPTIONS.read_text(encoding="utf-8")
    table = _scrape(text, row_re)
    assert len(table) > 100, "serve_options.cpp: the ServeOptionArity table was not found"
    _require_table_census(text, "constexpr std::array kServeOptionArities{", table, row_re, 100)
    _require_table_census(text, "constexpr std::array kImageServeOptionArities{", table, row_re, 5)
    return table


def image_serve_options() -> dict[str, str]:
    """Flag -> kind, from the image lane's own arity table in src/serve/image_serve_options.cpp.

    The parser reaches these through image_option_arity() (serve_options.cpp:234), so they are part
    of what infernix-serve accepts; the --help/coverage table is the copy in serve_options.cpp, so
    a row whose two copies disagree is a real defect and test_lane_arity_row_matches_the_serve_table
    says so.
    """
    row_re = r'ConfigOption\{"(--[a-z0-9-]+)"(?:,\s*(true|false))?(?:,\s*(true|false))?\}'
    text = IMAGE_SERVE_OPTIONS.read_text(encoding="utf-8")
    table = _scrape(text, row_re)
    assert len(table) >= 5, "image_serve_options.cpp: the lane's arity table was not found"
    _require_table_census(text, "constexpr std::array<product::ConfigOption, 5> kImageServeOptionArities{",
                          table, row_re, 5)
    return table


def form_controls() -> dict[str, str]:
    """Flag -> control kind, for the form's controls and the page's own fields."""
    text = FORM_OPTIONS.read_text(encoding="utf-8")
    controls = {
        match.group(2): match.group(1)
        for match in re.finditer(r'kind:\s*"(\w+)",\s*flag:\s*"(--[a-z0-9-]+)"', text)
    }
    for fields in re.finditer(r"fields:\s*\[([^\]]*)\]", text):
        for flag in re.findall(r'"(--[a-z0-9-]+)"', fields.group(1)):
            controls.setdefault(flag, "field")
    assert len(controls) > 80, "options.ts: the form's controls were not found"
    return controls


def string_list(path: Path, name: str) -> set[str]:
    text = path.read_text(encoding="utf-8")
    block = re.search(re.escape(name) + r"[^=\n]*=\s*(?:new Set\()?\[([^\]]*)\]", text)
    assert block, f"{path.name}: {name} was not found"
    return set(re.findall(r'"(--[a-z0-9-]+)"', block.group(1)))


def test_every_server_option_is_in_the_form_or_set_by_the_launcher() -> None:
    serve = serve_options()
    form = form_controls()
    launcher = string_list(FORM_OPTIONS, "LAUNCHER_FLAGS")
    missing = sorted(set(serve) - set(form) - launcher)
    assert not missing, (
        "infernix-serve options without a control in the launcher's Configure form "
        f"(add one to options.ts, or list it in LAUNCHER_FLAGS if the launcher sets it): {missing}"
    )
    overlap = sorted(set(form) & launcher)
    assert not overlap, f"both a control and a launcher-set flag: {overlap}"


def test_the_form_names_only_server_options() -> None:
    serve = serve_options()
    stale = sorted(set(form_controls()) - set(serve))
    assert not stale, f"controls for options infernix-serve does not have: {stale}"
    # --help, --option-table and --config are read before the option table; the rest must be in it.
    unknown = sorted(string_list(FORM_OPTIONS, "LAUNCHER_FLAGS") - set(serve) - {"--help", "--option-table", "--config"})
    assert not unknown, f"LAUNCHER_FLAGS names options infernix-serve does not have: {unknown}"


def test_switches_match_the_server() -> None:
    serve = serve_options()
    known_switches = string_list(FORM_ARGS, "KNOWN_SWITCHES")
    wrong = []
    for flag, kind in form_controls().items():
        if kind == "field" or flag not in serve:
            continue
        # A switch control for a switch, a list control for a repeatable option, any other
        # control for an option with one value.
        expected = {"switch": "switch", "list": "repeatable"}.get(kind, "value")
        if serve[flag] != expected:
            wrong.append(f"{flag}: a {kind} control, but the server's option is a {serve[flag]} one")
        # Until the server's --help has been read, the form tells switches from valued options
        # by this list.
        if kind == "switch" and flag not in known_switches:
            wrong.append(f"{flag}: a switch missing from KNOWN_SWITCHES in args.ts")
    assert not wrong, "; ".join(wrong)


def number_facts(block: str, over: bool = False) -> dict[str, float | None]:
    """A control's min and max, and the default its placeholder states as "N (default)". `over`: a model's own, where
    another placeholder means that no number is stated (None)."""
    bare = re.sub(r'"(?:[^"\\]|\\.)*"', '""', block)
    facts = {}
    for name in ("min", "max"):
        if found := re.search(rf"(?:^|[{{,])\s*{name}: (-?[\d.]+)", bare, re.M):
            facts[name] = json.loads(found.group(1))
    if found := re.search(r'placeholder: "(\d+(?:\.\d+)?) \(default\)"', block):
        facts["default"] = json.loads(found.group(1))
    elif over and "placeholder:" in bare:
        facts["default"] = None
    return facts


def form_limits() -> dict[str, dict]:
    """What options.ts says of its numbers and lists: options (flag -> number_facts), models (a model type's own,
    over them) and values (flag -> a list's values)."""
    text = FORM_OPTIONS.read_text(encoding="utf-8")
    listed = {
        name: re.findall(r'\{ value: "([^"]*)"', block)
        for name, block in re.findall(r"export const (\w+_OPTIONS) = \[(.*?)\n\];", text, re.S)
    }
    out: dict[str, dict] = {"options": {}, "models": {}, "values": {}}
    for control in re.split(r"\n\s*\{\s*\n\s*kind: ", text)[1:]:
        control = control.split("\n    },")[0]
        flag = re.search(r'flag: "(--[a-z0-9-]+)"', control).group(1)
        if control.startswith('"select"'):
            named = re.search(r"options: (\w+_OPTIONS)", control)
            block = re.search(r"options: \[(.*?)\]", control, re.S)
            out["values"][flag] = listed[named.group(1)] if named else (
                re.findall(r'\{ value: "([^"]*)"', block.group(1)) or re.findall(r'"([^"]*)"', block.group(1)))
        elif facts := number_facts(control):
            out["options"][flag] = facts
    models = re.search(r"const MODEL_LIMITS[^=]*= \{\n(.*?)\n\};", text, re.S).group(1)
    for model, block in re.findall(r"^  (\w+): \{\n(.*?)\n  \},", models, re.S | re.M):
        own = {flag: number_facts(limits, over=True) for flag, limits in re.findall(r'"(--[a-z0-9-]+)": \{(.*?)\}', block, re.S)}
        out["models"][model] = {flag: facts for flag, facts in own.items() if facts}
    return out


def test_the_forms_limits_values_and_defaults_are_the_checked_ones() -> None:
    form = form_limits()
    assert len(form["options"]) > 45 and len(form["values"]) > 15 and len(form["models"]) == 6, "options.ts was not read"
    checked = json.loads(LIMITS.read_text(encoding="utf-8"))
    wrong = [
        f"{part} {name}: the form has {form[part].get(name)}, the fixture {checked[part].get(name)}"
        for part in form
        for name in sorted(set(form[part]) | set(checked[part]))
        if form[part].get(name) != checked[part].get(name)
    ]
    assert not wrong, f"{LIMITS.name}, which test_option_matrix holds the server to: {wrong}"
    # The one limit that is the launcher's own: what its listener takes.
    launcher = re.search(r"kMaxRequestBytes = (\d+)ull << 20;", LAUNCHER.read_text(encoding="utf-8"))
    assert launcher and int(launcher.group(1)) == form["options"]["--max-request-mib"]["max"], "the launcher's largest request"


def form_excludes() -> dict[str, set[str]]:
    """Flag -> the options its control clears when it is set."""
    text = FORM_OPTIONS.read_text(encoding="utf-8")
    found = {}
    for control in re.split(r"\n\s*\{\s*\n\s*kind: ", text)[1:]:
        flag = re.search(r'flag:\s*"(--[a-z0-9-]+)"', control)
        excludes = re.search(r"excludes:\s*\[([^\]]*)\]", control)
        if flag and excludes:
            found[flag.group(1)] = set(re.findall(r'"(--[a-z0-9-]+)"', excludes.group(1)))
    return found


def test_options_the_server_refuses_together_clear_each_other() -> None:
    server = SERVE_OPTIONS.read_text(encoding="utf-8")
    pairs = re.findall(r'"(--[a-z0-9-]+) cannot be combined with (--[a-z0-9-]+)"', server)
    assert pairs, "serve_options.cpp: no refused pair was found"
    excludes = form_excludes()
    wrong = [f"{a} and {b}" for a, b in pairs if b not in excludes.get(a, ()) or a not in excludes.get(b, ())]
    assert not wrong, f"the server refuses these together, and the form offers them side by side: {wrong}"
    one_way = [f"{a} -> {b}" for a, others in excludes.items() for b in others if a not in excludes.get(b, ())]
    assert not one_way, f"controls that clear another which does not clear them: {one_way}"


def test_the_support_table_names_only_server_options() -> None:
    """Which model takes which option: the Engine's option table (src/runtime/contract/option_table.cpp, read by the
    launcher from infernix-serve --option-table) and the launcher's artifact checks (src/launcher/option_support.cpp);
    the form holds no gate."""
    table = (ROOT / "src" / "runtime" / "contract" / "option_table.cpp").read_text(encoding="utf-8")
    rows = set(re.findall(r'OptionRule\{"(--[a-z0-9-]+)"', table))
    assert len(rows) > 40, "option_table.cpp: the option table was not found"
    launcher = (ROOT / "src" / "launcher" / "option_support.cpp").read_text(encoding="utf-8")
    named = rows | set(re.findall(r'"(--[a-z0-9-]+)"', launcher))
    stale = sorted(named - set(serve_options()))
    assert not stale, f"the support tables name options infernix-serve does not have: {stale}"
    form = FORM_OPTIONS.read_text(encoding="utf-8")
    assert not re.search(r"^\s*when:", form, re.M), "options.ts gates a control by model: use the option table"


def test_every_tooltip_states_its_default() -> None:
    """A control's tooltip (`help`) says what the server does without the option: its default value, or that it is off or
    unset until set (the page adds what the model's default configuration sets, from its default_args)."""
    text = FORM_OPTIONS.read_text(encoding="utf-8")
    silent = []
    for control in re.split(r"\n\s*\{\s*\n\s*kind: ", text)[1:]:
        flag = re.search(r'flag:\s*"(--[a-z0-9-]+)"', control)
        help_text = re.search(r'help:\s*"((?:[^"\\]|\\.)*)"', control) or re.search(r"help:\s*`([^`]*)`", control)
        assert flag and help_text, f"options.ts: a control without a flag or a help literal near: {control[:80]!r}"
        if not re.search(r"default|\bunset\b|off unless set", help_text.group(1), re.I):
            silent.append(flag.group(1))
    assert not silent, f"controls whose tooltip does not state the default: {silent}"


def _row_failures(flag: str, kind: str) -> list[str]:
    """Everything wrong with one scraped row of the server's table. Empty means the row is covered."""
    serve = serve_options()
    form = form_controls()
    launcher = string_list(FORM_OPTIONS, "LAUNCHER_FLAGS")
    known_switches = string_list(FORM_ARGS, "KNOWN_SWITCHES")
    problems = []
    if flag not in serve:
        problems.append(f"{flag}: not in the server's table at all")
        return problems
    if serve[flag] != kind:
        problems.append(f"{flag}: the table says {kind}, the scrape says {serve[flag]}")
    in_form, in_launcher = flag in form, flag in launcher
    if not in_form and not in_launcher:
        problems.append(f"{flag}: no control in options.ts and not in LAUNCHER_FLAGS")
        return problems
    if in_form and in_launcher:
        problems.append(f"{flag}: both a control and a launcher-set flag")
    if not in_form:
        return problems
    control = form[flag]
    if control == "field":
        return problems
    expected = {"switch": "switch", "list": "repeatable"}.get(control, "value")
    if serve[flag] != expected:
        problems.append(f"{flag}: a {control} control, but the server's option is a {serve[flag]} one")
    if control == "switch" and flag not in known_switches:
        problems.append(f"{flag}: a switch missing from KNOWN_SWITCHES in args.ts")
    return problems


def _lane_row_failures(flag: str, kind: str) -> list[str]:
    """Everything wrong with one row of the image lane's arity table, which the parser reads as
    its own copy of the arity the --help table and this gate read from serve_options.cpp."""
    lane = image_serve_options()
    serve = serve_options()
    problems = []
    if flag not in lane:
        problems.append(f"{flag}: not in the lane's table")
        return problems
    if lane[flag] != kind:
        problems.append(f"{flag}: the lane's table says {kind}, the scrape says {lane[flag]}")
    if flag not in serve:
        problems.append(
            f"{flag}: a row of the lane's table that infernix-serve's own table does not carry, "
            "so --help and the launcher never see it"
        )
    elif serve[flag] != lane[flag]:
        problems.append(
            f"{flag}: the lane's table says {lane[flag]}, serve_options.cpp says {serve[flag]} "
            "-- the parser and --help disagree"
        )
    problems += _row_failures(flag, lane[flag])
    return problems


def test_option_row_is_covered(flag: str, kind: str) -> None:
    """One test per scraped row of the server's arity table: the row is real, the launcher form
    has a control for it (or the launcher sets it), and that control's kind matches the arity."""
    failures = _row_failures(flag, kind)
    assert not failures, "; ".join(failures)


def test_lane_arity_row_matches_the_serve_table(flag: str, kind: str) -> None:
    """One test per row of the image lane's own arity table: the row is real, the copy in
    serve_options.cpp has it with the SAME arity (the parser reads one copy, --help and this gate
    read the other), and it is covered by a control."""
    failures = _lane_row_failures(flag, kind)
    assert not failures, "; ".join(failures)


# One pytest case per scraped row, so a single row's problem is named on its own line and a
# shrunken scrape cannot hide behind a green set difference over the whole table.
ROW_TESTS = {
    "test_option_row_is_covered": (test_option_row_is_covered, lambda: sorted(serve_options().items())),
    "test_lane_arity_row_matches_the_serve_table": (
        test_lane_arity_row_matches_the_serve_table,
        lambda: sorted(image_serve_options().items()),
    ),
}
if pytest is not None:
    for _name, (_func, _rows) in ROW_TESTS.items():
        globals()[_name] = pytest.mark.parametrize("flag,kind", _rows())(globals()[_name])


if __name__ == "__main__":
    failures = 0
    for name, check in list(globals().items()):
        if name.startswith("test_") and callable(check) and name not in ROW_TESTS:
            try:
                check()
                print(f"ok    {name}")
            except AssertionError as error:
                failures += 1
                print(f"FAIL  {name}: {error}")
    for name, (func, rows) in ROW_TESTS.items():
        rows_failed = 0
        for flag, kind in rows():
            try:
                func(flag, kind)
            except AssertionError as error:
                rows_failed += 1
                failures += 1
                print(f"FAIL  {name}[{flag}]: {error}")
        print(f"ok    {name} ({len(rows())} rows)" if not rows_failed else
              f"      {name}: {rows_failed} of {len(rows())} rows failed")
    sys.exit(1 if failures else 0)
