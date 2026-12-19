"""Run the handwriting pipeline with python -m src.cli."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .config import (COURSE_ESSAY_MD, INVENTORY_PATH, OUTPUT_DIR, PAPER_MD, PAPER_PHOTOS_DIR,
                     QA_FLAGGED_PATH, USER_SAMPLES_DIR, PageLayout)
from .storage import read_json, write_json
from .writing_style import resolve_style


def _inventory(args):
    from .inventory import build_inventory

    doc = build_inventory(args.include_appendix)
    write_json(INVENTORY_PATH, doc, pretty=True)
    print(f"Wrote {len(doc['hanzi'])} Hanzi and {len(doc['sdt_reference_hanzi'])} references to {INVENTORY_PATH}")


def _capture(args):
    from tools.capture_app.server import create_server, lan_ipv4

    with create_server(args.host, args.port) as server:
        host, port = server.server_address
        address = lan_ipv4() if host == "0.0.0.0" else host
        print(f"Capture on a trusted network at http://{address}:{port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def _adb(args):
    from . import adb_bridge

    if args.command == "adb-install":
        adb_bridge.install(args.apk or adb_bridge.DEFAULT_APK, args.serial, args.no_launch)
    elif args.command == "adb-sync":
        adb_bridge.sync(args.serial, args.dry_run)
    else:
        adb_bridge.reverse(args.port, args.serial)


def _export_prose_runs(args):
    from .stage1_layout.extractor import extract_layout
    from .stage1_layout.prose_runs import export_document_prose_runs
    from .stage3_perturb import perturb_layout
    from .stage5_compose import find_stationery

    style = resolve_style(args.style)
    match = None if args.no_stationery_fit else find_stationery(args.paper_photos)
    _, geometry = match or (None, None)
    layout = PageLayout(ruled_paper=args.ruled)
    doc = extract_layout(
        paper_path=args.paper,
        include_appendix=args.include_appendix,
        layout=layout,
        stationery=geometry,
        style=style,
        seed=args.seed,
    )
    perturbed = perturb_layout(doc, seed=args.seed, style=style)
    manifest = export_document_prose_runs(perturbed, min_len=args.min_len, max_len=args.max_len)
    manifest["paper"] = str(args.paper)
    manifest["seed"] = args.seed
    write_json(args.output, manifest, pretty=True)
    print(
        f"Exported {manifest['run_count']} prose runs "
        f"({manifest['unique_text_count']} unique phrases across {manifest['page_count']} pages) "
        f"to {args.output}"
    )


def _qa(args):
    from .stage4_ink import resolve_font
    from .stage4_ink.qa import contact_sheet

    samples = read_json(args.strokes_json)
    if samples is None:
        raise ValueError(f"Missing Hanzi strokes in {args.strokes_json}")
    flagged = contact_sheet(samples, args.output, resolve_font())
    write_json(args.flagged_out, flagged, pretty=True)
    print(f"{len(samples)} Hanzi, {len(flagged)} flagged. Wrote {args.output} and {args.flagged_out}")


def _page_numbers(value):
    try:
        pages = {int(part) for part in value.split(",")}
        if min(pages) < 1:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Use positive, comma-separated page numbers, e.g. 1,3") from None
    return pages


def _overview(pages, path):
    """Use only the current render's saved photos, in document order."""
    from math import ceil, sqrt
    from PIL import Image

    cols = ceil(sqrt(len(pages)*1.4))
    width, height, gap = 960, 1358, 20
    sheet = Image.new("RGB", (cols*(width+gap)+gap, ceil(len(pages)/cols)*(height+gap)+gap),
                      (65, 65, 65))
    for i, page in enumerate(pages):
        with Image.open(page["paths"]["photo"]) as photo:
            photo.thumbnail((width, height), Image.Resampling.LANCZOS)
            x = gap + i%cols*(width+gap) + (width-photo.width)//2
            y = gap + i//cols*(height+gap) + (height-photo.height)//2
            sheet.paste(photo, (x, y))
    sheet.save(path, quality=94, subsampling=0)


def _render(args):
    start = perf_counter()
    from .inventory import APPENDIX, verify_document_coverage
    from .stage1_layout.extractor import extract_layout
    from .stage2_strokes import StrokePlanner
    from .stage3_perturb import perturb_layout
    from .stage4_ink import rasterize_page, resolve_font
    from .stage5_compose import compose_page, find_stationery

    style = resolve_style(args.style)
    source_path = args.paper
    if style.strict_inventory:
        source_text = Path(source_path).read_text(encoding="utf-8-sig")
        if not args.include_appendix:
            source_text = APPENDIX.split(source_text, 1)[0]
        verify_document_coverage(source_text)

    use_blender = args.renderer == "blender"
    export_pbr = args.export_pbr or use_blender
    if use_blender:
        from .stage5_compose.blender import blender_stationery, render_document, resolve_blender

        if args.synthetic_bg or args.no_stationery_fit:
            raise ValueError("--renderer blender needs stationery fitting. Remove --synthetic-bg "
                             "and --no-stationery-fit.")
        if not 1 <= args.samples <= 4096 or not 256 <= args.photo_height <= 16384:
            raise ValueError("Use --samples 1..4096 and --photo-height 256..16384")
        executable = resolve_blender(args.blender_bin)
        match = blender_stationery(args.paper_photos)
    else:
        match = None if args.synthetic_bg or args.no_stationery_fit else find_stationery(args.paper_photos)
    photo_path, geometry = match or (None, None)
    layout = PageLayout(ruled_paper=args.ruled)
    doc = extract_layout(paper_path=source_path, include_appendix=args.include_appendix,
                         layout=layout, stationery=geometry, style=style, seed=args.seed)
    count = len(doc["pages"])
    if args.pages and max(args.pages) > count:
        raise ValueError(f"Document has only {count} pages")
    t1 = perf_counter()
    # Perturb the whole document before filtering so isolated rerenders match.
    changed = perturb_layout(doc, seed=args.seed, style=style)
    t3 = perf_counter()
    planner = StrokePlanner(seed=args.seed, style=style)
    # Replay earlier selections so a page rendered separately uses exactly
    # the same handwriting variants as it does in a full document.
    plans = []
    for page in changed["pages"]:
        if args.pages and page["page_index"]+1 > max(args.pages):
            break
        plan = planner.plan_page(page)
        if not args.pages or page["page_index"]+1 in args.pages:
            plans.append(plan)
    t2 = perf_counter()
    timings = dict(layout=t1-start, perturb=t3-t1, plan=t2-t3, ink=0., compose=0., save=0.)
    root = args.output_dir or OUTPUT_DIR / ("rendered_blender" if use_blender else "rendered")
    root.mkdir(parents=True, exist_ok=True)
    coverage, structures = Counter(), Counter()
    font = resolve_font(args.fallback_font) if any(p["fallback_glyphs"] for p in plans) else None
    pages = []
    for plan in plans:
        index = plan["page_index"]
        number = index + 1
        stats = plan["coverage_stats"]
        coverage.update({k: v for k, v in stats.items() if k != "structures"})
        structures.update(stats["structures"])
        before = perf_counter()
        layers = rasterize_page(plan, seed=args.seed, ink_style=args.ink_style,
                                fallback_font=font, export_pbr=export_pbr)
        after_ink = perf_counter()
        background = None
        if not use_blender:
            photo, background = compose_page(
                layers.albedo, page_index=index, seed=args.seed, rule_lines_y=plan["rule_lines_y"],
                paper_photos_dir=args.paper_photos, synthetic_bg=args.synthetic_bg, return_info=True,
                photo_path=photo_path, stationery=geometry, stationery_fit=geometry is not None)
        after_photo = perf_counter()
        images = {"ink_rgba": layers.albedo, "flat": layers.flat()}
        if not use_blender:
            images["photo"] = photo
        if export_pbr:
            images.update(bump=layers.bump, roughness=layers.roughness)
        paths = {}
        for key, image in images.items():
            stem = root / f"{key}_page_{number:02d}"
            if key == "photo":
                path = stem.with_suffix(".jpg")
                if geometry:
                    image.save(path, quality=94, subsampling=0)
                else:
                    image.save(path, quality=90)
            else:
                path = stem.with_suffix(".png")
                image.save(path, compress_level=2, dpi=(layout.dpi, layout.dpi))
            paths[key] = str(path)
        end = perf_counter()
        timings["ink"] += after_ink-before
        timings["compose"] += after_photo-after_ink
        timings["save"] += end-after_photo
        pages.append({"page": number, "size_px": list(layers.albedo.size), "background": background,
                      "coverage_stats": stats, "paths": paths, "seconds": round(end-before, 3)})
        if use_blender:
            print(f"Page {number}/{count}  PBR  {end-before:.2f}s", flush=True)
        else:
            print(f"Page {number}/{count}  {background['detection']}  {end-before:.2f}s  {paths['photo']}", flush=True)
    if use_blender:
        before = perf_counter()
        settings = render_document(pages, root, source=photo_path, executable=executable,
                                   seed=args.seed, samples=args.samples, height=args.photo_height,
                                   device=args.device, save_blend=args.save_blend)
        timings["compose"] += perf_counter() - before
    if geometry and len(pages) > 1:
        _overview(pages, root / "overview.jpg")
    timings["total"] = perf_counter()-start
    report = {"seed": args.seed, "style": style.name, "paper": str(source_path),
              "ink_style": args.ink_style, "fallback_font": str(font) if font else None,
              "ruled": doc["layout"]["ruled_paper"], "include_appendix": args.include_appendix,
              "export_pbr": export_pbr, "renderer": args.renderer,
              "page_count": len(pages), "document_page_count": count, "dpi": layout.dpi,
              "coverage_stats": {**coverage, "structures": dict(structures)},
              "timings_seconds": {k: round(v, 4) for k, v in timings.items()}, "pages": pages}
    if use_blender:
        report["blender"] = settings
    if geometry:
        report["stationery"] = {**asdict(geometry), "writing_rows": geometry.writing_rows,
                                "layout": doc["layout"]}
    write_json(root / "report.json", report, pretty=True)
    print(f"Wrote {len(pages)} pages in {timings['total']:.2f}s and {root / 'report.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    install = commands.add_parser("adb-install", help="Install the native capture APK and seed tablet data")
    install.add_argument("--apk", type=Path, help="Default: android_capture debug APK")
    install.add_argument("--no-launch", action="store_true")
    sync = commands.add_parser("adb-sync", help="Validate and merge tablet samples and paper photos")
    sync.add_argument("--dry-run", action="store_true", help="Preview merged coverage without writing data")
    reverse = commands.add_parser("adb-reverse", help="Forward the web capture port over USB")
    reverse.add_argument("--port", type=int, default=8765)
    for command in (install, sync, reverse):
        command.add_argument("--serial", metavar="DEVICE", help="Serial from adb devices")
        command.set_defaults(run=_adb)
    inventory = commands.add_parser("inventory", help="Rebuild data/inventory.json")
    inventory.add_argument("--include-appendix", action="store_true")
    inventory.set_defaults(run=_inventory)
    capture = commands.add_parser("capture", help="Serve the tablet capture app")
    capture.add_argument("--host", default="0.0.0.0")
    capture.add_argument("--port", type=int, default=8765)
    capture.set_defaults(run=_capture)
    render = commands.add_parser("render", help="Render ink layers, white previews and camera photos")
    render.add_argument("--paper", type=Path, default=PAPER_MD,
                        help="Markdown source paper (default: original manuscript)")
    render.add_argument("--style", choices=("legacy", "course_essay", "planb_v14"), default="legacy",
                        help="Handwriting & layout preset (planb_v14 requires HANDWRITING_PLANB=1)")
    render.add_argument("--seed", type=int, default=42)
    render.add_argument("--ruled", action="store_true", help="Align baselines and rule synthetic paper")
    render.add_argument("--include-appendix", action="store_true")
    render.add_argument("--ink-style", choices=("blue-black", "black"), default="blue-black")
    render.add_argument("--fallback-font", type=Path)
    render.add_argument("--paper-photos", type=Path, default=PAPER_PHOTOS_DIR,
                        help="JPG/PNG directory. Optional <stem>.corners.json with [x,y] pairs clockwise from top left")
    render.add_argument("--synthetic-bg", action="store_true")
    render.add_argument("--no-stationery-fit", action="store_true",
                        help="Disable automatic letterhead margins, printed rules and page numbers")
    render.add_argument("--output-dir", type=Path, help="Default: output/rendered or output/rendered_blender")
    render.add_argument("--export-pbr", action="store_true", help="Save bump and roughness (automatic in Blender)")
    render.add_argument("--pages", type=_page_numbers, help="One-based pages, e.g. 1,3,5")
    render.add_argument("--renderer", choices=("opencv", "blender"), default="opencv",
                        help="Stage 5 backend (default: opencv)")
    cycles = render.add_argument_group("Blender Cycles (requires full-bleed ruled stationery)")
    cycles.add_argument("--blender-bin", type=Path, help="Executable (default: BLENDER_BIN, PATH or D:\\Blender)")
    cycles.add_argument("--device", choices=("auto", "cpu", "optix", "cuda"), default="auto",
                        help="auto tries OptiX, CUDA then CPU")
    cycles.add_argument("--samples", type=int, default=32, help="Cycles samples per pixel (default: 32)")
    cycles.add_argument("--photo-height", type=int, default=4096, help="Photo height in pixels (default: 4096)")
    cycles.add_argument("--save-blend", action="store_true", help="Pack each selected page as an editable scene")
    render.set_defaults(run=_render)
    qa = commands.add_parser("qa-contact-sheet", help="Check generated Hanzi and populate capture Tab 3")
    qa.add_argument("--strokes-json", type=Path, default=USER_SAMPLES_DIR / "hanzi_strokes.json")
    qa.add_argument("--output", type=Path, default=OUTPUT_DIR / "qa_contact_sheet.png")
    qa.add_argument("--flagged-out", type=Path, default=QA_FLAGGED_PATH)
    qa.set_defaults(run=_qa)
    prose = commands.add_parser(
        "export-prose-runs",
        help="Export contiguous Chinese prose runs as a DiffInk Colab manifest JSON",
    )
    prose.add_argument("--paper", type=Path, default=COURSE_ESSAY_MD,
                       help="Markdown source paper (default: course essay)")
    prose.add_argument("--style", choices=("legacy", "course_essay", "planb_v14"), default="course_essay")
    prose.add_argument("--seed", type=int, default=42)
    prose.add_argument("--ruled", action="store_true", default=True)
    prose.add_argument("--include-appendix", action="store_true")
    prose.add_argument("--paper-photos", type=Path, default=PAPER_PHOTOS_DIR)
    prose.add_argument("--no-stationery-fit", action="store_true")
    prose.add_argument("--min-len", type=int, default=2)
    prose.add_argument("--max-len", type=int, default=24)
    prose.add_argument("--output", type=Path, default=Path("data/diffink_prose_manifest.json"))
    prose.set_defaults(run=_export_prose_runs)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
