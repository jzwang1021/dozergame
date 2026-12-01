#!/usr/bin/env python3
"""把 demo_paths.json 内联进模板，生成离线可双击的 path_demo.html。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "demo_paths.json").read_text(encoding="utf-8"))
template = (HERE / "path_demo_template.html").read_text(encoding="utf-8")

payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
if "__DEMO_DATA__" not in template:
    raise SystemExit("模板缺少 __DEMO_DATA__ 占位符")
out = template.replace("__DEMO_DATA__", payload)
target = HERE / "path_demo.html"
target.write_text(out, encoding="utf-8")
print(f"生成 {target}（{target.stat().st_size/1024:.0f} KB，{len(data['trips'])} 个作业段）")
