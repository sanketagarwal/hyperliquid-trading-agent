import os
import sys
import types
import unittest
from decimal import Decimal
from unittest.mock import MagicMock, patch

try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    aiohttp_stub = types.ModuleType("aiohttp")
    aiohttp_stub.ClientError = OSError
    sys.modules["aiohttp"] = aiohttp_stub

try:
    import dotenv  # noqa: F401
except ModuleNotFoundError:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *a, **kw: False
    sys.modules["dotenv"] = dotenv_stub

try:
    import websocket._exceptions  # noqa: F401
except ModuleNotFoundError:
    ws_pkg = types.ModuleType("websocket")
    ws_exc = types.ModuleType("websocket._exceptions")
    ws_exc.WebSocketConnectionClosedException = ConnectionError
    sys.modules["websocket"] = ws_pkg
    sys.modules["websocket._exceptions"] = ws_exc

try:
    import eth_account  # noqa: F401
except ModuleNotFoundError:
    eth_stub = types.ModuleType("eth_account")
    eth_stub.Account = MagicMock()
    sys.modules["eth_account"] = eth_stub

try:
    from hyperliquid.utils.signing import order_request_to_order_wire
except ModuleNotFoundError:
    hl_pkg = types.ModuleType("hyperliquid")
    hl_info = types.ModuleType("hyperliquid.info")
    hl_info.Info = MagicMock()
    hl_exc = types.ModuleType("hyperliquid.exchange")
    hl_exc.Exchange = MagicMock()
    hl_utils = types.ModuleType("hyperliquid.utils")
    hl_const = types.ModuleType("hyperliquid.utils.constants")
    hl_const.MAINNET_API_URL = "https://api.hyperliquid.xyz"
    hl_const.TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"
    sys.modules["hyperliquid"] = hl_pkg
    sys.modules["hyperliquid.info"] = hl_info
    sys.modules["hyperliquid.exchange"] = hl_exc
    sys.modules["hyperliquid.utils"] = hl_utils
    sys.modules["hyperliquid.utils.constants"] = hl_const

    def _float_to_wire(x: float) -> str:
        rounded = f"{x:.8f}"
        if abs(float(rounded) - x) >= 1e-12:
            raise ValueError("float_to_wire causes rounding", x)
        if rounded == "-0.00000000":
            rounded = "0.00000000"
        return Decimal(rounded).normalize().__format__("f")

    def order_request_to_order_wire(order, asset: int) -> dict:
        wire_type = {}
        if "limit" in order["order_type"]:
            wire_type["limit"] = order["order_type"]["limit"]
        elif "trigger" in order["order_type"]:
            tr = order["order_type"]["trigger"]
            wire_type["trigger"] = {
                "isMarket": tr["isMarket"],
                "triggerPx": _float_to_wire(float(tr["triggerPx"])),
                "tpsl": tr["tpsl"],
            }
        return {
            "a": asset,
            "b": order["is_buy"],
            "p": _float_to_wire(float(order["limit_px"])),
            "s": _float_to_wire(float(order["sz"])),
            "r": order["reduce_only"],
            "t": wire_type,
        }

os.environ.setdefault("ANTHROPIC_API_KEY", "test-anthropic-key")
os.environ.setdefault("HYPERLIQUID_PRIVATE_KEY", "0x" + "22" * 32)

from src.risk_manager import RiskManager
from src.trading.hyperliquid_api import HyperliquidAPI


def is_valid_hl_perp_wire_price(wire_px: str, sz_decimals: int) -> bool:
    """Check Hyperliquid perp price rules: integers always valid; else <=5 sig figs and <= (6 - szDecimals) decimals."""
    d = Decimal(wire_px)
    if d <= 0:
        return False
    if d == d.to_integral_value():
        return True
    _, digits, exp = d.normalize().as_tuple()
    decimals = max(0, -exp)
    return len(digits) <= 5 and decimals <= (6 - sz_decimals)


class TestHyperliquidPriceTickRounding(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.info_patcher = patch("src.trading.hyperliquid_api.Info")
        self.exchange_patcher = patch("src.trading.hyperliquid_api.Exchange")
        self.info_patcher.start()
        self.exchange_patcher.start()

        self.api = HyperliquidAPI()
        self.api._meta_cache = [
            {
                "universe": [
                    {"name": "BTC", "szDecimals": 5},
                    {"name": "ETH", "szDecimals": 4},
                    {"name": "kPEPE", "szDecimals": 0},
                ]
            }
        ]
        self.api._hip3_meta_cache = {
            "xyz": [{"universe": [{"name": "xyz:GOLD", "szDecimals": 3}]}, []]
        }
        self.sent_wires = []

        def fake_order(name, is_buy, sz, limit_px, order_type, reduce_only=False):
            wire = order_request_to_order_wire(
                {
                    "coin": name,
                    "is_buy": is_buy,
                    "sz": sz,
                    "limit_px": limit_px,
                    "order_type": order_type,
                    "reduce_only": reduce_only,
                },
                0,
            )
            self.sent_wires.append((name, wire))
            return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 1}}]}}}

        self.api.exchange.order = fake_order
        self.rm = RiskManager()

    def tearDown(self):
        self.info_patcher.stop()
        self.exchange_patcher.stop()

    async def test_mandatory_sl_on_btc_rounds_to_valid_hyperliquid_tick(self):
        sl_px = self.rm.enforce_stop_loss(None, 87432.5, is_buy=True)
        await self.api.place_stop_loss("BTC", True, 0.0123456, sl_px)
        _, wire = self.sent_wires[-1]
        self.assertEqual(wire["s"], "0.01235")
        self.assertEqual(wire["p"], "83061")
        self.assertEqual(wire["t"]["trigger"]["triggerPx"], "83061")
        self.assertTrue(is_valid_hl_perp_wire_price(wire["p"], 5))

    async def test_btc_above_100k_preserves_integer_dollar_tick(self):
        await self.api.place_limit_buy("BTC", 0.01, 105432.75)
        _, wire = self.sent_wires[-1]
        self.assertEqual(wire["p"], "105433")
        self.assertTrue(is_valid_hl_perp_wire_price(wire["p"], 5))

    async def test_eth_limit_and_high_precision_tp_do_not_crash_or_exceed_5_sig_figs(self):
        await self.api.place_limit_sell("ETH", 0.25, 2592.84)
        await self.api.place_take_profit("ETH", True, 0.25, 2685.123456789)
        _, limit_wire = self.sent_wires[-2]
        _, tp_wire = self.sent_wires[-1]
        self.assertEqual(limit_wire["p"], "2592.8")
        self.assertEqual(tp_wire["p"], "2685.1")
        self.assertEqual(tp_wire["t"]["trigger"]["triggerPx"], "2685.1")
        self.assertTrue(is_valid_hl_perp_wire_price(limit_wire["p"], 4))
        self.assertTrue(is_valid_hl_perp_wire_price(tp_wire["p"], 4))

    async def test_sub_cent_perp_mandatory_sl_does_not_collapse_to_zero_or_exceed_6_decimals(self):
        sl_px = self.rm.enforce_stop_loss(None, 0.004215, is_buy=True)
        self.assertGreater(sl_px, 0.0)
        self.assertLess(sl_px, 0.004215)
        await self.api.place_stop_loss("kPEPE", True, 5000.7, sl_px)
        _, wire = self.sent_wires[-1]
        self.assertEqual(wire["s"], "5001")
        self.assertEqual(wire["p"], "0.004004")
        self.assertTrue(is_valid_hl_perp_wire_price(wire["p"], 0))

    async def test_hip3_dex_asset_uses_hip3_sz_decimals_for_price_rounding(self):
        await self.api.place_limit_buy("xyz:GOLD", 0.1234, 3124.567)
        _, wire = self.sent_wires[-1]
        self.assertEqual(wire["s"], "0.123")
        self.assertEqual(wire["p"], "3124.6")
        self.assertTrue(is_valid_hl_perp_wire_price(wire["p"], 3))


if __name__ == "__main__":
    unittest.main()
