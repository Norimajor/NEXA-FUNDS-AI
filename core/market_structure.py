from dataclasses import dataclass

import pandas as pd
@dataclass
class MarketStructureAnalyzer:
    lookback:int=150

    def analyze_arrays(
        self,
        swing_high,
        swing_low,
        high_prices,
        low_prices,
        start: int,
        end: int,
    ):
        start = max(start, end - self.lookback)
        highs = high_prices[start:end]
        lows = low_prices[start:end]
        highs = highs[
            swing_high[start:end].astype(bool, copy=False) & pd.notna(highs)
        ].astype(float, copy=False)
        lows = lows[
            swing_low[start:end].astype(bool, copy=False) & pd.notna(lows)
        ].astype(float, copy=False)
        return self._result(highs, lows)

    def analyze(self,df):
        w=df.tail(self.lookback).reset_index(drop=True)
        high_prices = (
            w["swing_high_price"].to_numpy()
            if "swing_high_price" in w
            else w["high"].to_numpy()
        )
        low_prices = (
            w["swing_low_price"].to_numpy()
            if "swing_low_price" in w
            else w["low"].to_numpy()
        )
        highs = high_prices[
            w["swing_high"].to_numpy(dtype=bool) & pd.notna(high_prices)
        ].astype(float, copy=False)
        lows = low_prices[
            w["swing_low"].to_numpy(dtype=bool) & pd.notna(low_prices)
        ].astype(float, copy=False)
        return self._result(highs, lows)

    @staticmethod
    def _result(highs, lows):
        s='NEUTRAL'
        if len(highs)>=2 and len(lows)>=2:
            hh,hl=highs[-1]>highs[-2],lows[-1]>lows[-2]; lh,ll=highs[-1]<highs[-2],lows[-1]<lows[-2]
            if hh and hl:s='BULLISH'
            elif lh and ll:s='BEARISH'
            elif hh and ll:s='EXPANSION'
            elif lh and hl:s='CONTRACTION'
        return {
            'structure': s,
            'last_swing_high': float(highs[-1]) if len(highs) else None,
            'previous_swing_high': float(highs[-2]) if len(highs) > 1 else None,
            'last_swing_low': float(lows[-1]) if len(lows) else None,
            'previous_swing_low': float(lows[-2]) if len(lows) > 1 else None,
        }
