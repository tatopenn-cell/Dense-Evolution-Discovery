import json
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
NAV_FILE = os.path.join(ROOT, "mkdocs.yml")
JS_FILE = os.path.join(ROOT, "docs", "javascripts", "sitemap.js")
HOME_FILE = os.path.join(ROOT, "docs", "index.md")


def unquote(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s


def read_nav():
    lines = open(NAV_FILE, encoding="utf-8").read().splitlines()
    nav = lines[lines.index("nav:") + 1:]
    root = {"children": []}
    stack = [(-1, root)]
    for ln in nav:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        if not ln.startswith(" "):
            break
        ind = len(ln) - len(ln.lstrip())
        body = ln.strip()[2:]
        while stack and stack[-1][0] >= ind:
            stack.pop()
        parent = stack[-1][1]
        m = re.match(r'^(".*?"|[^:]+?):\s*(\S+\.md)\s*$', body)
        if m:
            parent["children"].append({"title": unquote(m.group(1)), "file": m.group(2)})
        elif body.endswith(".md") and ":" not in body:
            parent["children"].append({"title": os.path.basename(body)[:-3], "file": body})
        else:
            node = {"title": unquote(body.rstrip(":")), "children": []}
            parent["children"].append(node)
            stack.append((ind, node))
    return root["children"]


def first_line(rel):
    path = os.path.join(ROOT, "docs", rel)
    if not os.path.exists(path):
        return ""
    out, started, fence = [], False, False
    for line in open(path, encoding="utf-8").read().splitlines():
        s = line.strip()
        if s.startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        skip = s.startswith(("#", "![", "|", ">", "---", "<", "$$", "!!!"))
        if skip or not s:
            if started:
                break
            continue
        started = True
        out.append(s)
    d = " ".join(out)
    d = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", d)
    d = re.sub(r"[`*_]", "", d)
    if len(d) > 190:
        d = d[:190].rsplit(" ", 1)[0] + "\u2026"
    return d


def fill(nodes):
    for n in nodes:
        if "file" in n:
            n["desc"] = first_line(n["file"])
        else:
            fill(n["children"])


def pages(node):
    if "file" in node:
        return [node]
    return [p for n in node["children"] for p in pages(n)]


def links(nodes):
    return " \u00b7 ".join(f"[{'Overview' if n['title'] == 'index' else n['title']}]({n['file']})" for n in nodes)


def index(nav):
    out = ["## Index", "", "Every page, in the order of the menu. To search by words, open the [map of the pages](map.md).", ""]
    for section in nav:
        if "file" in section:
            continue
        out += [f"### {section['title']}", ""]
        direct = [n for n in section["children"] if "file" in n]
        if direct:
            out += [links(direct), ""]
        for group in section["children"]:
            if "file" not in group:
                out.append(f"- **{group['title']}**: {links(pages(group))}")
        if len(direct) < len(section["children"]):
            out.append("")
    return "\n".join(out)


def write_home(nav):
    raw = open(HOME_FILE, "rb").read().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    a = text.index("<!-- index:start -->") + len("<!-- index:start -->")
    b = text.index("<!-- index:end -->")
    text = text[:a] + "\n" + index(nav) + text[b:]
    open(HOME_FILE, "wb").write(text.replace("\n", nl).encode("utf-8"))


def main():
    nav = read_nav()
    fill(nav)
    js = open(JS_FILE, encoding="utf-8").read()
    a = js.index("var DATA = ") + len("var DATA = ")
    b = js.index(";\n\n  var MACROS")
    js = js[:a] + json.dumps(nav, ensure_ascii=False) + js[b:]
    open(JS_FILE, "w", encoding="utf-8").write(js)
    write_home(nav)
    count = lambda ns: sum(1 if "file" in n else count(n["children"]) for n in ns)
    print("pages in the map:", count(nav))


if __name__ == "__main__":
    main()
