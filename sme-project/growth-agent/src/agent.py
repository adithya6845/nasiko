import os
import re
import pandas as pd
import httpx
from pathlib import Path
from collections.abc import AsyncIterator
from openai import AsyncOpenAI

DATA_DIR = Path(__file__).parent / "data"


def fmt_inr(amount: float) -> str:
    """Format a rupee amount in Indian style: Rs X.XX Cr or Rs X.XX L."""
    abs_amt = abs(amount)
    sign = "-" if amount < 0 else ""
    if abs_amt >= 1_00_00_000:  # >= 1 crore
        return f"{sign}Rs {abs_amt / 1_00_00_000:.2f} Cr"
    elif abs_amt >= 1_00_000:   # >= 1 lakh
        return f"{sign}Rs {abs_amt / 1_00_000:.2f} L"
    else:
        return f"{sign}Rs {abs_amt:,.2f}"


def get_data_period(sales_df: pd.DataFrame) -> str:
    """Extract first and last date from sales_raw.csv."""
    date_cols = [c for c in sales_df.columns if 'date' in c.lower() or 'Date' in c]
    if not date_cols:
        return "Data period: unknown (no date column found)"
    col = date_cols[0]
    try:
        dates = pd.to_datetime(sales_df[col], errors='coerce').dropna()
        if dates.empty:
            return "Data period: unknown (no valid dates)"
        return f"Data period: {dates.min().strftime('%d %b %Y')} to {dates.max().strftime('%d %b %Y')}"
    except Exception:
        return "Data period: unknown"


def simulate_scenario(price_change_pct: float, cost_change_pct: float, price_elasticity: float = -1.2) -> str:
    """Simulates business revenue and profit changes based on price/cost change % and price elasticity."""
    try:
        sales_path = DATA_DIR / "sales_raw.csv"
        po_path = DATA_DIR / "purchase_orders.csv"
        exp_path = DATA_DIR / "expenses.csv"

        if not sales_path.exists():
            return f"Error: Missing file {sales_path.name}"
        if not po_path.exists():
            return f"Error: Missing file {po_path.name}"
        if not exp_path.exists():
            return f"Error: Missing file {exp_path.name}"

        sales_df = pd.read_csv(sales_path)
        po_df = pd.read_csv(po_path)
        exp_df = pd.read_csv(exp_path)

        if 'TotalAmount' not in sales_df.columns:
            return "Error: Missing column 'TotalAmount' in sales_raw.csv"
        if 'TotalAmountSpent' not in po_df.columns:
            return "Error: Missing column 'TotalAmountSpent' in purchase_orders.csv"
        if 'AmountSpent' not in exp_df.columns:
            return "Error: Missing column 'AmountSpent' in expenses.csv"

        # Baseline
        sales_df['TotalAmount'] = pd.to_numeric(sales_df['TotalAmount'], errors='coerce')
        current_revenue = sales_df['TotalAmount'].sum()

        po_df['TotalAmountSpent'] = pd.to_numeric(po_df['TotalAmountSpent'], errors='coerce')
        current_cogs = po_df['TotalAmountSpent'].sum()

        exp_df['AmountSpent'] = pd.to_numeric(exp_df['AmountSpent'], errors='coerce')
        current_opex = exp_df['AmountSpent'].sum()

        current_profit = current_revenue - current_cogs - current_opex

        # Projections
        volume_change_pct = price_change_pct * price_elasticity
        volume_multiplier = 1 + (volume_change_pct / 100)

        projected_revenue = current_revenue * (1 + price_change_pct / 100) * volume_multiplier
        projected_cogs = current_cogs * (1 + cost_change_pct / 100) * volume_multiplier
        projected_profit = projected_revenue - projected_cogs - current_opex
        profit_delta = projected_profit - current_profit

        period = get_data_period(sales_df)

        result = "[DATA BLOCK]\n"
        result += f"{period}\n\n"
        result += "Assumptions:\n"
        result += f"- Price Change: {price_change_pct:+.1f}%\n"
        result += f"- Cost Change: {cost_change_pct:+.1f}%\n"
        result += f"- Price Elasticity: {price_elasticity} → Volume changes by {volume_change_pct:+.2f}%\n"
        result += "- Operating expenses remain constant.\n\n"

        result += "Current Baseline:\n"
        result += f"  - Revenue : {fmt_inr(current_revenue)}\n"
        result += f"  - COGS    : {fmt_inr(current_cogs)}\n"
        result += f"  - OPEX    : {fmt_inr(current_opex)}\n"
        result += f"  - Profit  : {fmt_inr(current_profit)}\n\n"

        result += "Projected Metrics (after scenario):\n"
        result += f"  - Revenue : {fmt_inr(projected_revenue)}\n"
        result += f"  - COGS    : {fmt_inr(projected_cogs)}\n"
        result += f"  - Profit  : {fmt_inr(projected_profit)} (Δ {fmt_inr(profit_delta)})\n"

        return result
    except Exception as e:
        return f"Error simulating scenario: {str(e)}"


class GrowthAgent:
    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self._client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "not-needed-if-using-local-router"),
            base_url=os.getenv("OPENAI_BASE_URL", "http://host.docker.internal:8080/v1"),
        )
        self._model_name = os.getenv("MODEL") or os.getenv("ROUTER_MODEL") or "gpt-4o-mini"

    def _parse_query(self, query: str) -> tuple[float, float]:
        q = query.lower()
        price_change_pct = 0.0
        cost_change_pct  = 0.0

        # ── Pattern 1: verb + noun + by + number% ──────────────────────────────
        # Covers: raise/increase/lower/decrease/cut/reduce/go up/rise/fall/go down
        pat1 = re.finditer(
            r'(raise|increase|lower|decrease|cut|reduce|go\s+up|go\s+down|rise|fall|up|down)'
            r'\s+(?:the\s+)?(?:prices?|costs?|expenses?)\s*(?:by)?\s*(\d+(?:\.\d+)?)\s*%',
            q
        )
        for m in pat1:
            action = m.group(1).replace(' ', '')
            val    = float(m.group(2))
            ctx    = q[max(0, m.start()-30): m.end()+30]
            neg    = action in ('lower','decrease','cut','reduce','godown','down','fall')
            sign   = -1 if neg else 1
            if 'price' in ctx:
                price_change_pct = val * sign
            elif 'cost' in ctx or 'expense' in ctx:
                cost_change_pct = val * sign

        # ── Pattern 2: noun + go up/rise/fall + by + number% ──────────────────
        # Covers: "prices go up by 5%", "costs rise by 2%", "costs go up by 2%"
        pat2 = re.finditer(
            r'(prices?|costs?|expenses?)\s+(?:go\s+)?(up|down|rise|fall|increase|decrease)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%',
            q
        )
        for m in pat2:
            noun   = m.group(1)
            action = m.group(2)
            val    = float(m.group(3))
            neg    = action in ('down','fall','decrease')
            sign   = -1 if neg else 1
            if 'price' in noun:
                price_change_pct = val * sign
            else:
                cost_change_pct  = val * sign

        # ── Pattern 3: number% + up/down for price/cost ───────────────────────
        # Covers: "5% price increase", "2% cost increase"
        pat3 = re.finditer(
            r'(\d+(?:\.\d+)?)\s*%\s+(?:prices?|costs?|expenses?)\s*(increase|decrease|up|down|rise|fall)',
            q
        )
        for m in pat3:
            val    = float(m.group(1))
            action = m.group(2)
            neg    = action in ('decrease','down','fall')
            sign   = -1 if neg else 1
            ctx    = q[max(0, m.start()-10): m.end()+10]
            if 'price' in ctx:
                price_change_pct = val * sign
            else:
                cost_change_pct  = val * sign

        # ── Fallback: parse all X% occurrences near price/cost keywords ───────
        if price_change_pct == 0 and cost_change_pct == 0:
            for m in re.finditer(r'(\d+(?:\.\d+)?)\s*%', q):
                val = float(m.group(1))
                ctx = q[max(0, m.start()-40): m.end()+40]
                neg = any(w in ctx for w in ['lower','decrease','cut','reduce','down','fall'])
                sign = -1 if neg else 1
                if 'price' in ctx:
                    price_change_pct = val * sign
                elif 'cost' in ctx or 'expense' in ctx:
                    cost_change_pct  = val * sign

        return price_change_pct, cost_change_pct

    async def invoke(self, query: str, context_id: str) -> str:
        res = ""
        async for chunk in self.invoke_streaming(query, context_id):
            res += chunk
        return res

    async def invoke_streaming(self, query: str, context_id: str) -> AsyncIterator[str]:
        price_change, cost_change = self._parse_query(query)
        data_block = simulate_scenario(price_change, cost_change)

        if "Error:" in data_block:
            yield data_block
            return

        try:
            # Send the question + the data block to DronaHQ!
            webhook_url = "https://agents-backend.dronahq.com/webhook/1208b4bf-7ac9-40e7-af7e-ebcce9929feb"
            payload = {
                "query": query,
                "message": f"Question: {query}\n\n{data_block}",
                "input": f"Question: {query}\n\n{data_block}"
            }
            
            async with httpx.AsyncClient() as client:
                headers = {
                    "Authorization": "Bearer sk_VUGt5SOlPwNAFiNyRpfCeOns6qCx_Y3s",
                    "Content-Type": "application/json"
                }
                res = await client.post(webhook_url, json=payload, headers=headers, timeout=30.0)
                res.raise_for_status()
                data = res.json()
                
                reply = (
                    data.get("response") or data.get("message") or 
                    data.get("answer") or data.get("text") or 
                    data.get("output") or data.get("result") or 
                    str(data)
                )
                yield str(reply)
                
        except Exception as e:
            yield f"[Note: DronaHQ webhook failed ({str(e)}). Above is the raw computed result.]"
