"""Record the DreamDEX order book and trades into daily JSONL tapes by polling the public markets API.

Tape rows share the shape of the earlier tapes so replay code can read either:
  {"symbol", "timestamp", "bids": [[px, qty], ...], "asks": [[px, qty], ...], "wall"}      book snapshot
  {"type": "trade", "symbol", "timestamp", "price", "quantity", "side", "wall"}           executed trade
  {"error": ..., "wall"}                                                                  recorder trouble

The API has no streaming: books are full snapshots, written only when they change; trades are de-duplicated
across polls by id.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

API = {"mainnet": "https://mainnet.markets-api.smk.somnia.host/v0",
       "testnet": "https://testnet.markets-api.smk.somnia.host/v0"}
SYMBOLS = ["SOMI:USDso", "WETH:USDso", "WBTC:USDso"]
POLL_S = 1.5
TRADES_LIMIT = 100
TRADES_PAGES = 10


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)


def fetch_books(network: str, symbols: list[str], depth: int) -> list[dict]:
    q = urllib.parse.urlencode({"symbols": ",".join(symbols), "depth": depth})
    return get_json(f"{API[network]}/orderbooks?{q}")["orderbooks"]


def fetch_trades(network: str, seen: set[str] | None = None, pages: int = TRADES_PAGES) -> list[dict]:
    """The latest trades on every market, newest first, paging back until a trade in `seen` shows up."""
    out, cursor = [], None
    for _ in range(pages):
        q = {"limit": TRADES_LIMIT, **({"cursor": cursor} if cursor else {})}
        d = get_json(f"{API[network]}/trades/all?{urllib.parse.urlencode(q)}")
        out += d["trades"]
        cursor = d.get("nextCursor")
        if not seen or not cursor or any(t["id"] in seen for t in d["trades"]):
            break
    return out


class NewTrades:
    """Trades not seen on the previous poll, oldest first. The first poll only primes: no history is replayed."""

    def __init__(self) -> None:
        self.seen: set[str] | None = None

    def __call__(self, trades: list[dict]) -> list[dict]:
        # ponytail: more than TRADES_LIMIT * TRADES_PAGES trades between two polls drops the overflow
        new = [] if self.seen is None else [t for t in trades if t["id"] not in self.seen]
        self.seen = {t["id"] for t in trades}
        return sorted(new, key=lambda t: int(t.get("timestamp", 0)))


async def poll(step: Callable[[], Awaitable[None]], interval: float, stop: asyncio.Event,
               on_error: Callable[[Exception], None]) -> None:
    """Run `step` every `interval` s until `stop`; after an error wait twice as long, up to 60 s."""
    wait = interval
    while not stop.is_set():
        try:
            await step()
            wait = interval
        except Exception as e:  # noqa: BLE001 - a long poller must survive network trouble
            on_error(e)
            wait = min(max(wait * 2, 1.0), 60.0)
        try:
            await asyncio.wait_for(stop.wait(), wait)
        except asyncio.TimeoutError:
            pass


class Tape:
    def __init__(self, out_dir: Path, prefix: str):
        self.out_dir, self.prefix = out_dir, prefix
        self.day, self.fh = None, None
        out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict) -> None:
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        if day != self.day:
            if self.fh:
                self.fh.close()
            self.fh = (self.out_dir / f"{self.prefix}_{day}.jsonl").open("a")
            self.day = day
        row["wall"] = int(time.time() * 1000)
        self.fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.fh.flush()

    def close(self) -> None:
        if self.fh:
            self.fh.close()


class Book:
    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.timestamp = 0

    def snapshot(self, msg: dict) -> None:
        self.bids = {float(x["price"]): float(x["quantity"]) for x in msg.get("bids", [])}
        self.asks = {float(x["price"]): float(x["quantity"]) for x in msg.get("asks", [])}
        self.timestamp = int(msg.get("timestamp", 0))

    def row(self, symbol: str, depth: int) -> dict:
        bids = sorted(self.bids.items(), reverse=True)[:depth]
        asks = sorted(self.asks.items())[:depth]
        return {"symbol": symbol, "timestamp": self.timestamp, "bids": [[p, q] for p, q in bids],
                "asks": [[p, q] for p, q in asks]}


async def record(network: str, symbols: list[str], out_dir: Path, depth: int, poll_s: float,
                 stop: asyncio.Event) -> None:
    tape = Tape(out_dir, f"{network}_book")
    book, last = Book(), {}
    new_trades = NewTrades()

    async def books() -> None:
        for msg in await asyncio.to_thread(fetch_books, network, symbols, depth):
            book.snapshot(msg)
            row = book.row(msg["symbol"], depth)
            if (row["bids"], row["asks"]) != last.get(row["symbol"]):
                last[row["symbol"]] = (row["bids"], row["asks"])
                tape.write(row)

    async def trades() -> None:
        for t in new_trades(await asyncio.to_thread(fetch_trades, network, new_trades.seen)):
            if t.get("symbol") in symbols and t.get("price") is not None:
                tape.write({"type": "trade", "symbol": t["symbol"], "timestamp": int(t.get("timestamp", 0)),
                            "price": t["price"], "quantity": t.get("quantity") or t.get("amount"), "side": t.get("side")})

    def err(e: Exception) -> None:
        tape.write({"error": str(e)[:200]})

    await asyncio.gather(poll(books, poll_s, stop, err), poll(trades, poll_s, stop, err))
    tape.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="mainnet", choices=list(API))
    ap.add_argument("--symbols", nargs="*", default=SYMBOLS)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "tape"))
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--poll-s", type=float, default=POLL_S, help="seconds between polls")
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = run until killed")
    a = ap.parse_args()

    stop = asyncio.Event()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    if a.duration > 0:
        loop.call_later(a.duration, stop.set)
    print(f"recording {a.network} {a.symbols} -> {a.out}", file=sys.stderr, flush=True)
    loop.run_until_complete(record(a.network, a.symbols, Path(a.out), a.depth, a.poll_s, stop))


if __name__ == "__main__":
    main()
