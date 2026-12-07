"""Scrape one-way Google Flights results (price + CO2) for every route/date/cabin.

Each search is one page load of a Google Flights `?tfs=` URL, which encodes the
route, date, cabin class and trip type as a small protobuf message. Rows are appended to the output CSV as soon as a search finishes, and every
search is recorded in a `.done` log next to it, so the run can be killed and
restarted with the same --out and it will pick up where it left off.

    python scraper/google_flights.py --limit 3          # quick test
    python scraper/google_flights.py                    # full run
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import itertools
import logging
import os
import random
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from playwright.async_api import Page, TimeoutError as PWTimeout, async_playwright

DEFAULT_CITIES = "DEL,BOM,BLR,MAA,CCU,HYD"
CABINS = {"economy": 1, "premium_economy": 2, "business": 3, "first": 4}

FIELDS = [
    "scraped_at", "origin", "destination", "departure_date", "days_to_departure", "cabin",
    "airline", "departure_time", "arrival_time", "arrival_date", "duration_min",
    "stops", "layovers", "price", "currency", "co2_kg", "co2_vs_typical_pct",
    "price_level", "cabin_note",
]

RESULT_SEL = "li div[aria-label^='From ']"
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], 1)}

SUMMARY_RE = re.compile(
    r"From (?P<price>[\d,]+) .*?\. "
    r"(?P<stops>Nonstop|\d+ stops?) flight with (?P<airline>.+?)\. "
    r"Leaves .+? at (?P<dep>\d{1,2}:\d{2}\s?[AP]M) on \w+, (?P<dep_md>\w+ \d+) "
    r"and arrives at .+? at (?P<arr>\d{1,2}:\d{2}\s?[AP]M) on \w+, (?P<arr_md>\w+ \d+)\. "
    r"Total duration (?P<dur>[^.]+)\.\s*(?P<cabin_note>[\w ]+ Class(?: \+ [\w ]+ Class)*)?",
    re.S,
)
CO2_RE = re.compile(r"estimate: ([\d,]+) kilograms\. (?:([+-]\d+)% emissions|Average)")

log = logging.getLogger("flights")


def _varint(n: int) -> bytes:
    out = b""
    while True:
        b, n = n & 0x7F, n >> 7
        if not n:
            return out + bytes([b])
        out += bytes([b | 0x80])


def _field(num: int, value: int | str | bytes) -> bytes:
    if isinstance(value, int):
        return _varint(num << 3) + _varint(value)
    data = value.encode() if isinstance(value, str) else value
    return _varint(num << 3 | 2) + _varint(len(data)) + data


def search_url(origin: str, dest: str, day: date, cabin: str, currency: str) -> str:
    # FlightData{2: date, 13: Airport{2: from}, 14: Airport{2: to}}
    leg = _field(2, day.isoformat()) + _field(13, _field(2, origin)) + _field(14, _field(2, dest))
    # Info{3: [FlightData], 8: [passenger=ADULT], 9: seat class, 19: trip=ONE_WAY}
    info = _field(3, leg) + _field(8, 1) + _field(9, CABINS[cabin]) + _field(19, 2)
    tfs = base64.urlsafe_b64encode(info).decode().rstrip("=")
    return f"https://www.google.com/travel/flights?tfs={tfs}&hl=en&curr={currency}"


def parse_duration(text: str) -> int | None:
    parts = dict((u, int(n)) for n, u in re.findall(r"(\d+)\s*(day|hr|min)", text))
    if not parts:
        return None
    return parts.get("day", 0) * 1440 + parts.get("hr", 0) * 60 + parts.get("min", 0)


def resolve_date(month_day: str, ref: date) -> date:
    """'November 21' -> date, choosing the year so it is on/after ref (handles Dec->Jan)."""
    month, day = month_day.split()
    d = date(ref.year, MONTHS[month], int(day))
    return d if d >= ref - timedelta(days=1) else d.replace(year=ref.year + 1)


def parse_flight(summary: str, co2: str | None, layovers: list[str], dep_day: date) -> dict | None:
    m = SUMMARY_RE.search(summary)
    if not m:
        return None
    stops = 0 if m["stops"] == "Nonstop" else int(m["stops"].split()[0])
    co2_kg = co2_pct = None
    if co2 and (c := CO2_RE.search(co2)):
        co2_kg = int(c[1].replace(",", ""))
        co2_pct = int(c[2]) if c[2] else 0
    return {
        "airline": m["airline"],
        "departure_time": m["dep"],
        "arrival_time": m["arr"],
        "arrival_date": resolve_date(m["arr_md"], dep_day).isoformat(),
        "duration_min": parse_duration(m["dur"]),
        "stops": stops,
        "layovers": " | ".join(layovers),
        "price": int(m["price"].replace(",", "")),
        "co2_kg": co2_kg,
        "co2_vs_typical_pct": co2_pct,
        "cabin_note": m["cabin_note"],
    }


async def read_results(page: Page) -> list:
    """[summary label, CO2 label, [layover labels]] for every flight row on the page."""
    return await page.eval_on_selector_all(RESULT_SEL, """els => els.map(s => {
        const li = s.closest('li');
        const c = li.querySelector("[aria-label^='Carbon emissions estimate']");
        const lay = [...li.querySelectorAll("[aria-label^='Layover']")].map(e => e.getAttribute('aria-label'));
        return [s.getAttribute('aria-label'), c && c.getAttribute('aria-label'), lay];
    })""")


async def settle(page: Page, min_wait: int = 500, timeout: int = 15_000) -> None:
    """Wait until the number of results stops changing for ~1.5 s (polling; the page's CSP blocks wait_for_function)."""
    await page.wait_for_timeout(min_wait)
    last, stable = -1, 0
    for _ in range(timeout // 500):
        n = await page.locator(RESULT_SEL).count()
        stable = stable + 1 if n == last and n > 0 else 0
        if stable >= 3:
            return
        last = n
        await page.wait_for_timeout(500)


class Blocked(Exception):
    pass


class NoResults(Exception):
    pass


async def scrape_one(page: Page, origin: str, dest: str, day: date, cabin: str, currency: str) -> list[dict]:
    await page.goto(search_url(origin, dest, day, cabin, currency), wait_until="domcontentloaded")
    if "/sorry/" in page.url or await page.locator("form#captcha-form").count():
        raise Blocked(page.url)
    oops = page.get_by_text("Oops, something went wrong")
    try:
        await page.locator(RESULT_SEL).or_(oops).first.wait_for(timeout=30_000)
    except PWTimeout:
        # Only a visible "no results" message counts as a genuinely empty search;
        # anything else (error page, slow load) is an error and gets retried.
        if await page.get_by_text(re.compile(r"^No (results|flights)", re.I)).locator("visible=true").count():
            raise NoResults()
        raise
    if await oops.locator("visible=true").count():
        raise RuntimeError("Google showed 'Oops, something went wrong'")

    # Read early and keep the most complete read: the page sometimes renders results
    # and then blanks itself on a background refresh, and CO2 labels fill in late.
    def completeness(rows):
        return len(rows), sum(1 for _, co2, _ in rows if co2)

    await page.wait_for_timeout(1000)
    raw = await read_results(page)
    await page.wait_for_timeout(1500)
    raw = max(raw, await read_results(page), key=completeness)
    more = page.locator("[aria-label='View more flights']")
    if await more.count():
        try:
            await more.first.click(timeout=5000)
            await settle(page, min_wait=1500)
            raw = max(raw, await read_results(page), key=completeness)
        except PWTimeout:
            pass
    if not raw:  # list was re-rendering under us; retry rather than record an empty search
        raise RuntimeError("results disappeared while reading")

    level = None
    heading = page.locator("[role=heading]", has_text="Prices are currently")
    if await heading.count():
        level = (await heading.first.inner_text()).split()[-1].lower()

    seen, rows = set(), []
    for summary, co2, layovers in raw:
        if summary in seen:  # some flights appear in both "Top flights" and "Other flights"
            continue
        seen.add(summary)
        row = parse_flight(summary, co2, layovers, day)
        if row is None:
            log.warning("unparsed flight label: %s", summary[:200])
            continue
        row["price_level"] = level
        rows.append(row)
    if not rows:  # every label failed to parse: page layout probably changed
        raise RuntimeError("no flight labels could be parsed")
    return rows


async def snapshot(page: Page, args, key: str, attempt: int) -> None:
    """Save a screenshot of a failed search next to the output, for debugging."""
    debug_dir = Path(args.out).with_suffix(".debug")
    debug_dir.mkdir(exist_ok=True)
    try:
        await page.screenshot(path=debug_dir / f"{key.replace(',', '_')}_{attempt}.png")
    except Exception:
        pass


async def worker(name, browser, queue, writer, out_f, done_f, lock, args):
    ctx = page = None
    blocks = searches = 0
    while True:
        try:
            cabin, origin, dest, day = queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        if searches % 50 == 0:  # fresh context now and then so the tab doesn't bloat overnight
            if ctx:
                await ctx.close()
            ctx = await browser.new_context(locale="en-US", timezone_id=args.timezone)
            page = await ctx.new_page()
        searches += 1
        key = f"{cabin},{origin},{dest},{day.isoformat()}"
        for attempt in range(1, args.retries + 2):
            try:
                rows = await scrape_one(page, origin, dest, day, cabin, args.currency)
                break
            except NoResults:
                # The "no results" check has false positives on half-loaded pages,
                # so only trust it once every attempt agrees.
                await snapshot(page, args, key, attempt)
                if attempt > args.retries:
                    rows = []
                    break
                log.warning("[%s] %s attempt %d: no results shown, retrying", name, key, attempt)
                await asyncio.sleep(10 * attempt)
            except Blocked as e:
                blocks += 1
                if blocks > args.max_blocks:
                    log.error("[%s] blocked again (%s), giving up; rerun later to resume", name, e)
                    await ctx.close()
                    return
                log.warning("[%s] blocked (%s); sleeping %d min", name, e, args.block_wait)
                await asyncio.sleep(args.block_wait * 60)
            except Exception as e:  # timeouts, navigation errors
                log.warning("[%s] %s attempt %d failed: %s", name, key, attempt, str(e).splitlines()[0])
                await snapshot(page, args, key, attempt)
                await asyncio.sleep(10 * attempt)
        else:
            log.error("[%s] %s failed after retries, will retry on next run", name, key)
            continue

        now = datetime.now()
        async with lock:
            for r in rows:
                writer.writerow({
                    "scraped_at": now.isoformat(timespec="seconds"),
                    "origin": origin, "destination": dest,
                    "departure_date": day.isoformat(),
                    "days_to_departure": (day - now.date()).days,
                    "cabin": cabin,
                    "currency": args.currency, **r,
                })
            # fsync the rows before marking the search done, so a hard kill can
            # never leave a search in .done whose rows didn't reach the disk
            out_f.flush()
            os.fsync(out_f.fileno())
            done_f.write(f"{key},{len(rows)}\n")
            done_f.flush()
            os.fsync(done_f.fileno())
            args.progress += 1
            log.info("[%s] %s: %d flights  (%d/%d)", name, key, len(rows), args.progress, args.total)
        await asyncio.sleep(random.uniform(args.min_delay, args.max_delay))
    if ctx:
        await ctx.close()


async def main(args):
    cities = [c.strip().upper() for c in args.cities.split(",")]
    days = [args.start + timedelta(n) for n in range((args.end - args.start).days + 1)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done_path = out.with_suffix(".done")
    done = set()
    if done_path.exists():
        done = {",".join(l.split(",")[:4]) for l in done_path.read_text().splitlines() if l}

    # cabin-major order: if the run is cut short you still have complete economy data
    cabins = [c.strip() for c in args.cabins.split(",")]
    if bad := set(cabins) - set(CABINS):
        sys.exit(f"unknown cabin(s): {', '.join(bad)}")
    todo = [(c, o, d, day) for c in cabins for o, d in itertools.permutations(cities, 2) for day in days
            if f"{c},{o},{d},{day.isoformat()}" not in done]
    if args.limit:
        todo = todo[:args.limit]
    log.info("%d searches done earlier, %d to go -> %s", len(done), len(todo), out)
    if not todo:
        return

    queue = asyncio.Queue()
    for t in todo:
        queue.put_nowait(t)
    args.progress, args.total = 0, len(todo)

    new_file = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="") as out_f, done_path.open("a") as done_f:
        writer = csv.DictWriter(out_f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        lock = asyncio.Lock()
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=not args.headed)
            await asyncio.gather(*(
                worker(f"w{i}", browser, queue, writer, out_f, done_f, lock, args)
                for i in range(args.workers)))
            await browser.close()
    log.info("finished: %d/%d searches this run", args.progress, args.total)


def parse_args(argv=None):
    iso = date.fromisoformat
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=DEFAULT_CITIES, help="comma-separated IATA codes; all ordered pairs are searched")
    p.add_argument("--cabins", default=",".join(CABINS), help=f"comma-separated, from: {', '.join(CABINS)}")
    p.add_argument("--start", type=iso, default=date(2026, 11, 1))
    p.add_argument("--end", type=iso, default=date(2027, 2, 28))
    p.add_argument("--out", default=f"csv/raw/flights_{date.today().isoformat()}.csv")
    p.add_argument("--currency", default="INR")
    p.add_argument("--timezone", default="Asia/Kolkata")
    p.add_argument("--workers", type=int, default=2, help="parallel browser tabs")
    p.add_argument("--min-delay", type=float, default=3)
    p.add_argument("--max-delay", type=float, default=8)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--block-wait", type=int, default=30, help="minutes to pause when Google shows a CAPTCHA")
    p.add_argument("--max-blocks", type=int, default=3)
    p.add_argument("--limit", type=int, help="only do the first N pending searches (testing)")
    p.add_argument("--headed", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(Path(args.out).with_suffix(".log"))])
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        sys.exit("interrupted; rerun with the same --out to resume")
