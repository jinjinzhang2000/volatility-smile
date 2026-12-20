#!/usr/bin/env python3
"""Structured decision insights and HTML report builder for volatility-smile.

Turns raw smile / skew metrics and skew_history.csv into five concise,
email-friendly sections:
  0. Executive Summary & Holdings Watchlist (金/银/铜/螺纹钢/铁矿石/焦煤)
  1. Anomalies (异动雷达)
  2. Signals Table (市场信号: 股指与ETF / 商品期权)
  3. Arbitrage & Relative-Value Ideas (套利与结构机会)
  4. Timing Playbook (股票与商品择时参考)
"""

from datetime import datetime
import html
import os

import pandas as pd

SKEW_HISTORY_FILE = "output/data/skew_history.csv"

DISPLAY_NAMES = {
    '50etf': '上证50ETF',
    '300etf': '沪深300ETF',
    '500etf': '中证500ETF',
    'kc50etf': '科创50ETF',
    'cybetf': '创业板ETF',
    'io': '沪深300股指 (IO)',
    'mo': '中证1000股指 (MO)',
    'ho': '上证50股指 (HO)',
    'au': '黄金 (AU)',
    'ag': '白银 (AG)',
    'cu': '铜 (CU)',
    'rb': '螺纹钢 (RB)',
    'i': '铁矿石 (I)',
    'jm': '焦煤 (JM)',
    'fg': '玻璃 (FG)',
    'sr': '白糖 (SR)',
    'ru': '天然橡胶 (RU)',
}

EQUITY_ORDER = ['ho', '50etf', 'io', '300etf', '500etf', 'mo', 'kc50etf', 'cybetf']
COMMODITY_ORDER = ['au', 'ag', 'cu', 'rb', 'i', 'jm', 'fg', 'sr', 'ru']

# User's core holdings & closely related ferrous complex
HOLDINGS_CODES = {'au', 'ag', 'cu', 'rb', 'i', 'jm'}
HOLDINGS_NOTES = {
    'au': '避险/黄金',
    'ag': '贵金属/高弹性',
    'cu': '宏观/有色',
    'rb': '黑色/钢材',
    'i': '黑色/铁矿',
    'jm': '黑色/焦煤',
}


def _esc(text):
    return html.escape(str(text))


def _load_history_front_month(history_path=SKEW_HISTORY_FILE):
    """Return dict[product_lower] -> DataFrame sorted by date (1 row per date)."""
    if not os.path.exists(history_path):
        return {}
    try:
        df = pd.read_csv(history_path)
    except Exception:
        return {}
    if df.empty or 'product' not in df.columns or 'date' not in df.columns:
        return {}

    df['product_norm'] = df['product'].astype(str).str.lower()
    df['date_str'] = df['date'].astype(str).str[:10]
    for col in ('days', 'atm_iv', 'skew_25d', 'butterfly_25d'):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    out = {}
    for code, sub in df.groupby('product_norm'):
        if 'days' in sub.columns:
            sub = sub.sort_values(['date_str', 'days'])
        else:
            sub = sub.sort_values('date_str')
        front = sub.groupby('date_str', as_index=False).first()
        out[code] = front.sort_values('date_str').reset_index(drop=True)
    return out


def _extract_snapshot(code, metrics, session_date_fmt, hist_df):
    """Build one normalized snapshot dict for a product."""
    if not metrics:
        return None
    mats = sorted(metrics.keys())
    near_mat = mats[0]
    far_mat = mats[-1]
    near = metrics[near_mat]
    far = metrics[far_mat]

    atm_iv = float(near.get('atm_iv', 0.0))
    skew = float(near.get('skew_25d', 0.0))
    butterfly = float(near.get('butterfly_25d', 0.0) or 0.0)
    near_days = int(near.get('days', 0) or 0)
    far_days = int(far.get('days', 0) or 0)
    far_iv = float(far.get('atm_iv', atm_iv))
    term_spread = far_iv - atm_iv if len(mats) >= 2 and far_days > near_days else None
    skew_ratio = (skew / atm_iv) if atm_iv > 1e-6 else 0.0

    # History comparison (exclude current session_date_fmt if already appended)
    prev_date = None
    gap_days = None
    d_iv = None
    d_skew = None
    prev_skew = None
    n_days = 0
    iv_pct_all = None
    skew_pct_all = None
    skew_pct_60 = None
    iv_pct_60 = None

    if hist_df is not None and not hist_df.empty:
        full = hist_df.dropna(subset=['skew_25d', 'atm_iv'])
        n_days = len(full)
        if n_days >= 10:
            skew_pct_all = float((full['skew_25d'] < skew).mean() * 100)
            iv_pct_all = float((full['atm_iv'] < atm_iv).mean() * 100)
            tail60 = full.tail(60)
            skew_pct_60 = float((tail60['skew_25d'] < skew).mean() * 100)
            iv_pct_60 = float((tail60['atm_iv'] < atm_iv).mean() * 100)

        prior = full[full['date_str'] < session_date_fmt]
        if not prior.empty:
            p = prior.iloc[-1]
            prev_date = str(p['date_str'])
            d_iv = atm_iv - float(p['atm_iv'])
            prev_skew = float(p['skew_25d'])
            d_skew = skew - prev_skew
            try:
                gap_days = (
                    datetime.strptime(session_date_fmt, '%Y-%m-%d')
                    - datetime.strptime(prev_date, '%Y-%m-%d')
                ).days
            except Exception:
                gap_days = None

    # Normalized signal label (avoids comparing silver 48% IV vs rebar 10% IV raw)
    if skew_ratio >= 0.12 or (skew_pct_all is not None and skew_pct_all >= 85 and skew > 0.5):
        sig_label, sig_color = 'Put偏贵/防御强', '#c62828'
    elif skew <= -0.5 or skew_ratio <= -0.05:
        sig_label, sig_color = 'Call偏贵/偏进攻', '#1565c0'
    elif (skew_pct_all is not None and skew_pct_all <= 20) or (abs(skew_ratio) < 0.04 and atm_iv < 16):
        sig_label, sig_color = 'Put便宜/可低成本对冲', '#2e7d32'
    elif skew_ratio >= 0.06:
        sig_label, sig_color = '轻度防御', '#ef6c00'
    else:
        sig_label, sig_color = '中性', '#546e7a'

    return {
        'code': code,
        'name': DISPLAY_NAMES.get(code, code.upper()),
        'is_holding': code in HOLDINGS_CODES,
        'holding_tag': HOLDINGS_NOTES.get(code, ''),
        'near_mat': near_mat,
        'near_days': near_days,
        'far_mat': far_mat,
        'far_days': far_days,
        'atm_iv': atm_iv,
        'skew': skew,
        'skew_ratio': skew_ratio,
        'butterfly': butterfly,
        'term_spread': term_spread,
        'prev_date': prev_date,
        'gap_days': gap_days,
        'd_iv': d_iv,
        'd_skew': d_skew,
        'prev_skew': prev_skew,
        'n_days': n_days,
        'iv_pct_all': iv_pct_all,
        'skew_pct_all': skew_pct_all,
        'iv_pct_60': iv_pct_60,
        'skew_pct_60': skew_pct_60,
        'sig_label': sig_label,
        'sig_color': sig_color,
    }


def analyze_snapshots(skew_metrics, trade_date_fmt, history_path=SKEW_HISTORY_FILE):
    """Collect structured snapshots for all equity & commodity products."""
    hist_map = _load_history_front_month(history_path)
    snaps = {}
    for code, metrics in (skew_metrics or {}).items():
        c = str(code).lower()
        snap = _extract_snapshot(c, metrics, trade_date_fmt, hist_map.get(c))
        if snap is not None:
            snaps[c] = snap
    return snaps


def _detect_anomalies(snaps):
    items = []
    for code, s in snaps.items():
        prefix = f"★ {s['name']}" if s['is_holding'] else s['name']
        if s['d_iv'] is not None:
            prev_iv = s['atm_iv'] - s['d_iv']
            rel = (s['d_iv'] / prev_iv) if prev_iv > 0 else 0
            if s['d_iv'] >= 2.0 or rel >= 0.15:
                items.append((
                    'IV 跳升', '#c62828',
                    f"{prefix} 近月 ATM IV {prev_iv:.1f}% → {s['atm_iv']:.1f}% ({s['d_iv']:+.1f}pp)"
                ))
            elif s['d_iv'] <= -2.0 or rel <= -0.15:
                items.append((
                    'IV 急降', '#2e7d32',
                    f"{prefix} 近月 ATM IV {prev_iv:.1f}% → {s['atm_iv']:.1f}% ({s['d_iv']:+.1f}pp)"
                ))

        if s['d_skew'] is not None and abs(s['d_skew']) >= 1.2:
            direction = '变陡（Put溢价抬升）' if s['d_skew'] > 0 else '压缩（Put溢价回落）'
            items.append((
                'Skew 异动', '#ef6c00',
                f"{prefix} 25d Skew {s['prev_skew']:+.2f}% → {s['skew']:+.2f}% ({s['d_skew']:+.2f}pp，{direction})"
            ))

        if s['prev_skew'] is not None and s['prev_skew'] * s['skew'] < 0 and abs(s['skew'] - s['prev_skew']) >= 0.4:
            turn = '转正（Put转贵）' if s['skew'] > 0 else '转负（Call转贵）'
            items.append((
                '偏度翻转', '#6a1b9a',
                f"{prefix} Skew 由 {s['prev_skew']:+.2f}% → {s['skew']:+.2f}%，{turn}"
            ))

        if s['term_spread'] is not None and s['term_spread'] <= -0.5:
            items.append((
                '期限倒挂', '#b71c1c',
                f"{prefix} 近月 {s['atm_iv']:.1f}% (剩{s['near_days']}天) > 远月 {s['atm_iv'] + s['term_spread']:.1f}% (剩{s['far_days']}天)，倒挂 {s['term_spread']:+.1f}pp（警惕短期事件冲击）"
            ))

        if s['butterfly'] >= 1.0:
            items.append((
                '肥尾溢价', '#4e342e',
                f"{prefix} 25d Butterfly {s['butterfly']:+.2f}%，市场对极端尾部波动定价偏高"
            ))
    return items


def _find_rv_opportunities(snaps):
    ideas = []

    def pair_check(a_code, b_code, title, threshold=1.0, note_high='', note_low=''):
        a, b = snaps.get(a_code), snaps.get(b_code)
        if not a or not b:
            return
        iv_diff = a['atm_iv'] - b['atm_iv']
        sk_diff = a['skew'] - b['skew']
        if abs(iv_diff) >= threshold:
            note = note_high if iv_diff > 0 else note_low
            ideas.append((
                title,
                f"{a['name']} IV {a['atm_iv']:.1f}% vs {b['name']} {b['atm_iv']:.1f}%（差 {iv_diff:+.1f}pp，Skew 差 {sk_diff:+.2f}pp）。{note}"
            ))

    # Same-underlying ETF vs Index option RV
    pair_check(
        '300etf', 'io', '同标的价差：300ETF vs IO', threshold=0.8,
        note_high='300ETF 隐波偏高，买保护优先用 IO，卖波动率优先 300ETF。',
        note_low='IO 隐波偏高，买保护优先用 300ETF，卖波动率优先 IO。'
    )
    pair_check(
        '50etf', 'ho', '同标的价差：50ETF vs HO', threshold=0.8,
        note_high='50ETF 隐波偏高，买保护优先用 HO，卖波动率优先 50ETF。',
        note_low='HO 隐波偏高，买保护优先用 50ETF，卖波动率优先 HO。'
    )

    # Style / cross-asset volatility spreads
    if 'mo' in snaps and 'io' in snaps:
        diff = snaps['mo']['atm_iv'] - snaps['io']['atm_iv']
        sk_diff = snaps['mo']['skew'] - snaps['io']['skew']
        ideas.append((
            '风格波动率差：中证1000 (MO) vs 沪深300 (IO)',
            f"MO IV {snaps['mo']['atm_iv']:.1f}% vs IO {snaps['io']['atm_iv']:.1f}%（小盘溢价 {diff:+.1f}pp，Skew 差 {sk_diff:+.2f}pp）。"
            + ('小盘溢价显著，若看好风格收敛可关注卖 MO 波动率/买 IO 保护。' if diff >= 10 else '大小盘波动率差处于常规区间。')
        ))

    if 'kc50etf' in snaps and '300etf' in snaps:
        diff = snaps['kc50etf']['atm_iv'] - snaps['300etf']['atm_iv']
        ideas.append((
            '成长溢价：科创50ETF vs 300ETF',
            f"科创50 IV {snaps['kc50etf']['atm_iv']:.1f}% vs 300ETF {snaps['300etf']['atm_iv']:.1f}%（差 {diff:+.1f}pp）。"
        ))
    if 'cybetf' in snaps and '300etf' in snaps:
        diff = snaps['cybetf']['atm_iv'] - snaps['300etf']['atm_iv']
        ideas.append((
            '成长溢价：创业板ETF vs 300ETF',
            f"创业板 IV {snaps['cybetf']['atm_iv']:.1f}% vs 300ETF {snaps['300etf']['atm_iv']:.1f}%（差 {diff:+.1f}pp）。"
        ))

    # Industry chain divergence
    if 'rb' in snaps and 'fg' in snaps:
        sk_diff = snaps['rb']['skew'] - snaps['fg']['skew']
        if abs(sk_diff) >= 1.0:
            ideas.append((
                '地产链偏度背离：螺纹钢 (RB) vs 玻璃 (FG)',
                f"RB Skew {snaps['rb']['skew']:+.2f}% vs FG {snaps['fg']['skew']:+.2f}%（差 {sk_diff:+.2f}pp），RB 下行保护定价明显更贵。"
            ))
    if 'ag' in snaps and 'au' in snaps:
        iv_diff = snaps['ag']['atm_iv'] - snaps['au']['atm_iv']
        ideas.append((
            '贵金属波动率差：白银 (AG) vs 黄金 (AU)',
            f"AG IV {snaps['ag']['atm_iv']:.1f}% vs AU {snaps['au']['atm_iv']:.1f}%（白银高出 {iv_diff:+.1f}pp），弹性与波动率溢价显著高于黄金。"
        ))

    # Structure tips: calendar on inverted curve, put spread on high skew, cheap hedge on low skew
    inverted = [s for s in snaps.values() if s['term_spread'] is not None and s['term_spread'] <= -0.5]
    if inverted:
        names = '、'.join(s['name'] for s in inverted)
        ideas.append(('日历价差（倒挂结构）', f"{names} 出现近高远低倒挂，若无持续性事件催化剂，可关注卖近买远日历价差。"))

    rich_puts = [s for s in snaps.values() if s['skew_ratio'] >= 0.12 and s['skew'] >= 1.0]
    if rich_puts:
        names = '、'.join(f"{s['name']}({s['skew']:+.2f}%)" for s in rich_puts)
        ideas.append(('防守结构优化：用价差替代裸买 Put', f"{names} 归一化 Put 偏度偏贵，直接买虚值 Put 性价比低，建议改用熊市看跌价差（Put Spread）降本。"))

    cheap_hedges = [
        s for s in snaps.values()
        if s['code'] in EQUITY_ORDER and s['atm_iv'] < 18 and s['skew'] < 1.0
    ]
    if cheap_hedges:
        names = '、'.join(f"{s['name']}(IV {s['atm_iv']:.1f}%/Skew {s['skew']:+.2f}%)" for s in cheap_hedges)
        ideas.append(('低成本尾部对冲窗口', f"{names} 处于低波且平缓偏度状态，适合给 A 股多头配置低成本虚值 Put 保险。"))

    return ideas


def _build_timing_playbook(snaps):
    eq_notes = []
    large = [snaps[c] for c in ('ho', '50etf', 'io', '300etf') if c in snaps]
    small_growth = [snaps[c] for c in ('500etf', 'mo', 'kc50etf', 'cybetf') if c in snaps]

    if large:
        avg_iv = sum(s['atm_iv'] for s in large) / len(large)
        avg_sk = sum(s['skew'] for s in large) / len(large)
        if avg_iv < 16 and avg_sk < 1.0:
            eq_notes.append(
                f"<strong>大盘（50/300）：低波偏自满</strong>（均值 IV {avg_iv:.1f}%、Skew {avg_sk:+.2f}%）。"
                "情绪平稳但保护便宜，持仓者可逢高顺手配少量虚值 Put，勿在高位过度加杠杆追涨。"
            )
        elif avg_iv >= 22 and avg_sk >= 2.0:
            eq_notes.append(
                f"<strong>大盘（50/300）：高波恐慌定价</strong>（均值 IV {avg_iv:.1f}%、Skew {avg_sk:+.2f}%）。"
                "往往对应短期急跌阶段，不宜恐慌杀跌，可留意波动率见顶回落后的左侧分批布局窗口。"
            )
        else:
            eq_notes.append(
                f"<strong>大盘（50/300）：中性震荡</strong>（均值 IV {avg_iv:.1f}%、Skew {avg_sk:+.2f}%），"
                "跟随趋势和仓位纪律即可。"
            )

    if small_growth:
        labels = '、'.join(f"{s['name']}({s['atm_iv']:.1f}%)" for s in small_growth)
        avg_iv = sum(s['atm_iv'] for s in small_growth) / len(small_growth)
        avg_sk = sum(s['skew'] for s in small_growth) / len(small_growth)
        eq_notes.append(
            f"<strong>中小盘与成长：</strong>{labels}，均值 IV {avg_iv:.1f}%、Skew {avg_sk:+.2f}%。"
            + ("波动率仍处高弹性区间，仓位控制优先于择时赌方向；若备兑卖出虚值 Call，权利金较丰厚。"
               if avg_iv >= 24 else "弹性回归常态，可按常规趋势信号参与。")
        )

    cmd_notes = []
    metals = [snaps[c] for c in ('au', 'ag', 'cu') if c in snaps]
    ferrous = [snaps[c] for c in ('rb', 'i', 'jm') if c in snaps]
    others = [snaps[c] for c in ('fg', 'sr', 'ru') if c in snaps]

    if metals:
        parts = []
        for s in metals:
            pct_txt = f"分位{s['skew_pct_all']:.0f}%" if s['skew_pct_all'] is not None else ''
            parts.append(f"{s['name']} IV {s['atm_iv']:.1f}%/Skew {s['skew']:+.2f}%{' '+pct_txt if pct_txt else ''}")
        cu = snaps.get('cu')
        cu_tip = "；铜的 IV/偏度偏高，警惕宏观回调风险，保护优先用价差。" if (cu and cu['skew_ratio'] >= 0.10) else ""
        cmd_notes.append(f"<strong>金银铜（★ 持仓）：</strong>{'；'.join(parts)}{cu_tip}")

    if ferrous:
        parts = []
        for s in ferrous:
            pct_txt = f"分位{s['skew_pct_all']:.0f}%" if s['skew_pct_all'] is not None else ''
            parts.append(f"{s['name']} IV {s['atm_iv']:.1f}%/Skew {s['skew']:+.2f}%{' '+pct_txt if pct_txt else ''}")
        cmd_notes.append(
            f"<strong>黑色钢矿焦（★ 持仓）：</strong>{'；'.join(parts)}。"
            "普遍呈现「偏度偏贵、防御意愿强」，持有多头时若担心下跌，优先用熊市 Put 价差而非裸买 Put。"
        )

    if others:
        call_rich = [s['name'] for s in others if s['skew'] < -0.3]
        if call_rich:
            cmd_notes.append(
                f"<strong>其他商品（反向偏度提示）：</strong>{'、'.join(call_rich)} 的 Call 相对 Put 更贵，"
                "市场更倾向防踏空/押上行弹性，与黑色系防御形成鲜明对比。"
            )

    return eq_notes, cmd_notes


def _fmt_delta(val):
    if val is None:
        return '<span style="color:#9e9e9e">—</span>'
    color = '#c62828' if val > 0.05 else ('#2e7d32' if val < -0.05 else '#607d8b')
    return f'<span style="color:{color}">{val:+.1f}</span>'


def _fmt_pct(pct, n_days):
    if pct is None:
        return f'<span style="color:#9e9e9e">分位样本不足（仅历史{n_days}日）</span>'
    flag = '·样本偏少' if n_days < 40 else ''
    return f'{pct:.0f}%分位 <span style="color:#90a4ae;font-size:11px">(历史{n_days}日{flag})</span>'


def _render_table(rows, title):
    if not rows:
        return ''
    trs = []
    for s in rows:
        star = '<span style="color:#e65100;font-weight:bold">★ </span>' if s['is_holding'] else ''
        row_bg = '#fff8e1' if s['is_holding'] else '#ffffff'
        term = '—' if s['term_spread'] is None else (
            f'<span style="color:#c62828;font-weight:bold">{s["term_spread"]:+.1f}pp (倒挂)</span>'
            if s['term_spread'] <= -0.5 else f'{s["term_spread"]:+.1f}pp'
        )
        trs.append(
            f'<tr style="background:{row_bg};border-bottom:1px solid #eceff1">'
            f'<td style="padding:8px 10px;white-space:nowrap">{star}<strong>{_esc(s["name"])}</strong>'
            f'<div style="color:#90a4ae;font-size:11px">{_esc(s["near_mat"])} · 剩{s["near_days"]}天到期</div></td>'
            f'<td style="padding:8px 10px;text-align:right"><strong>{s["atm_iv"]:.1f}%</strong>'
            f'<div style="font-size:11px">{_fmt_delta(s["d_iv"])} · {_fmt_pct(s["iv_pct_all"], s["n_days"])}</div></td>'
            f'<td style="padding:8px 10px;text-align:right"><strong>{s["skew"]:+.2f}%</strong>'
            f'<div style="font-size:11px">{_fmt_delta(s["d_skew"])} · {_fmt_pct(s["skew_pct_all"], s["n_days"])}</div></td>'
            f'<td style="padding:8px 10px;text-align:right">{s["skew_ratio"]:.2f}</td>'
            f'<td style="padding:8px 10px;text-align:right">{term}</td>'
            f'<td style="padding:8px 10px;text-align:right">{s["butterfly"]:+.2f}%</td>'
            f'<td style="padding:8px 10px;white-space:nowrap"><span style="color:{s["sig_color"]};font-weight:600;font-size:12px">{_esc(s["sig_label"])}</span></td>'
            f'</tr>'
        )
    return f"""
    <h3 style="margin:18px 0 8px 0;color:#263238;font-size:15px">{_esc(title)}</h3>
    <div style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:13px;background:#fff;border:1px solid #e0e0e0">
        <thead>
          <tr style="background:#263238;color:#fff;font-size:12px">
            <th style="padding:8px 10px;text-align:left">标的 / 近月到期</th>
            <th style="padding:8px 10px;text-align:right">近月 ATM IV（Δ / 历史分位）</th>
            <th style="padding:8px 10px;text-align:right">25d Skew（Δ / 历史分位）</th>
            <th style="padding:8px 10px;text-align:right">Skew/IV</th>
            <th style="padding:8px 10px;text-align:right">期限(远−近)</th>
            <th style="padding:8px 10px;text-align:right">Butterfly</th>
            <th style="padding:8px 10px;text-align:left">信号</th>
          </tr>
        </thead>
        <tbody>{''.join(trs)}</tbody>
      </table>
    </div>
    """


def build_key_takeaways(snaps):
    bullets = []
    # Gap notice
    gaps = [s['gap_days'] for s in snaps.values() if s['gap_days'] is not None]
    max_gap = max(gaps) if gaps else None

    # Holdings headline
    holdings = [snaps[c] for c in ('au', 'ag', 'cu', 'rb', 'i', 'jm') if c in snaps]
    if holdings:
        top_sk = max(holdings, key=lambda x: x['skew_ratio'])
        top_iv = max(holdings, key=lambda x: x['atm_iv'])
        bullets.append(
            f"<strong>持仓关注：</strong>波动率最高为 <strong>{top_iv['name']}</strong>（IV {top_iv['atm_iv']:.1f}%），"
            f"相对偏度最贵为 <strong>{top_sk['name']}</strong>（Skew {top_sk['skew']:+.2f}%，Skew/IV {top_sk['skew_ratio']:.2f}）。"
        )

    # Equity headline
    eq_rows = [snaps[c] for c in EQUITY_ORDER if c in snaps]
    if eq_rows:
        cheapest = min(eq_rows, key=lambda x: x['atm_iv'])
        richest = max(eq_rows, key=lambda x: x['atm_iv'])
        bullets.append(
            f"<strong>A股宽基与成长：</strong>IV 最低 <strong>{cheapest['name']}</strong>（{cheapest['atm_iv']:.1f}%，Skew {cheapest['skew']:+.2f}%），"
            f"最高 <strong>{richest['name']}</strong>（{richest['atm_iv']:.1f}%，Skew {richest['skew']:+.2f}%）。"
        )

    # Inverted term structure headline
    inv = [s['name'] for s in snaps.values() if s['term_spread'] is not None and s['term_spread'] <= -0.5]
    if inv:
        bullets.append(f"<strong>期限结构倒挂：</strong>{'、'.join(inv)} 近月 IV 高于远月，短期事件/波动冲击偏强。")

    # Reverse skew commodities
    rev = [f"{s['name']}({s['skew']:+.2f}%)" for s in snaps.values() if s['code'] in COMMODITY_ORDER and s['skew'] <= -0.5]
    if rev:
        bullets.append(f"<strong>反向偏度（Call 偏贵）：</strong>{'、'.join(rev)}。")

    return bullets, max_gap


def generate_modern_html_report(results, trade_date=None, history_path=SKEW_HISTORY_FILE):
    """Render the upgraded HTML report covering all 4 decision modules."""
    if trade_date and len(str(trade_date)) >= 8 and str(trade_date)[:8].isdigit():
        raw = str(trade_date)[:8]
        date_fmt = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    else:
        date_fmt = datetime.now().strftime("%Y-%m-%d")

    snaps = analyze_snapshots(results.get('skew_metrics', {}), date_fmt, history_path=history_path)
    takeaways, max_gap = build_key_takeaways(snaps)
    anomalies = _detect_anomalies(snaps)
    rv_ideas = _find_rv_opportunities(snaps)
    eq_notes, cmd_notes = _build_timing_playbook(snaps)

    equity_rows = [snaps[c] for c in EQUITY_ORDER if c in snaps]
    commodity_rows = [snaps[c] for c in COMMODITY_ORDER if c in snaps]
    holding_rows = [snaps[c] for c in ('au', 'ag', 'cu', 'rb', 'i', 'jm') if c in snaps]

    # Gap banner
    gap_banner = ''
    if max_gap is not None and max_gap > 7:
        gap_banner = (
            f'<div style="background:#fff3e0;border-left:4px solid #ef6c00;padding:10px 14px;'
            f'margin:12px 0;font-size:13px;color:#e65100">'
            f'⚠️ <strong>数据间隔提醒：</strong>本次距上次存档间隔 <strong>{max_gap} 天</strong>，'
            f'表中 Δ（变动）为相对上次存档日的跨期变化，非单日变动。</div>'
        )

    takeaways_html = ''.join(f'<li style="margin:5px 0">{b}</li>' for b in takeaways) or '<li>本次无可用样本。</li>'

    # Holdings cards
    holding_cards = []
    for s in holding_rows:
        pct_str = f"全样本{s['skew_pct_all']:.0f}%分位(历史{s['n_days']}日)" if s['skew_pct_all'] is not None else f"仅历史{s['n_days']}日"
        holding_cards.append(
            f'<td style="padding:10px;background:#fff;border:1px solid #ffe0b2;border-radius:6px;vertical-align:top;width:33%">'
            f'<div style="font-size:13px;font-weight:bold;color:#e65100">★ {_esc(s["name"])}</div>'
            f'<div style="font-size:11px;color:#8d6e63;margin-bottom:4px">{_esc(s["holding_tag"])} · 剩{s["near_days"]}天到期</div>'
            f'<div style="font-size:13px">IV <strong>{s["atm_iv"]:.1f}%</strong> ({_fmt_delta(s["d_iv"])})</div>'
            f'<div style="font-size:13px">Skew <strong>{s["skew"]:+.2f}%</strong> ({_fmt_delta(s["d_skew"])})</div>'
            f'<div style="font-size:11px;color:#546e7a;margin-top:3px">Skew/IV {s["skew_ratio"]:.2f} · {pct_str}</div>'
            f'<div style="font-size:11px;color:{s["sig_color"]};font-weight:600;margin-top:3px">{_esc(s["sig_label"])}</div>'
            f'</td>'
        )
    holding_grid = ''
    if holding_cards:
        row_chunks = []
        for idx in range(0, len(holding_cards), 3):
            chunk = holding_cards[idx:idx + 3]
            while len(chunk) < 3:
                chunk.append('<td style="width:33%"></td>')
            row_chunks.append('<tr>' + ''.join(chunk) + '</tr>')
        holding_grid = (
            '<h2 style="font-size:16px;color:#e65100;margin:20px 0 8px 0">★ 持仓重点盯防（金 / 银 / 铜 / 钢矿焦）</h2>'
            '<table style="width:100%;border-collapse:separate;border-spacing:6px">'
            + ''.join(row_chunks) + '</table>'
        )

    # Anomalies HTML
    if anomalies:
        anom_html = ''.join(
            f'<li style="margin:5px 0"><span style="display:inline-block;padding:1px 6px;'
            f'border-radius:3px;background:{color};color:#fff;font-size:11px;margin-right:6px">{_esc(tag)}</span>'
            f'{_esc(msg)}</li>'
            for tag, color, msg in anomalies
        )
    else:
        anom_html = '<li style="color:#607d8b">本次未检测到显著 IV 跳变、Skew 翻转或期限倒挂异动。</li>'

    # RV / Arb HTML
    if rv_ideas:
        rv_html = ''.join(
            f'<li style="margin:6px 0"><strong>{_esc(t)}：</strong>{_esc(desc)}</li>'
            for t, desc in rv_ideas
        )
    else:
        rv_html = '<li style="color:#607d8b">暂未发现显著跨标的或期限错配。</li>'

    eq_timing_html = ''.join(f'<li style="margin:5px 0">{x}</li>' for x in eq_notes) or '<li>暂无股指/ETF 数据。</li>'
    cmd_timing_html = ''.join(f'<li style="margin:5px 0">{x}</li>' for x in cmd_notes) or '<li>暂无商品数据。</li>'

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>期权波动率决策日报 - {date_fmt}</title>
</head>
<body style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;margin:0;padding:16px;background:#f5f7fa;color:#263238;line-height:1.5">
  <div style="max-width:860px;margin:0 auto;background:#ffffff;border-radius:8px;padding:22px 24px;border:1px solid #e0e6ed">
    <h1 style="margin:0;font-size:21px;color:#1a237e">📊 期权波动率决策日报</h1>
    <div style="font-size:13px;color:#607d8b;margin-top:4px">
      交易日：<strong>{date_fmt}</strong> · Skew 口径：<strong>25d Put IV − 25d Call IV</strong>（正值 = Put 更贵 / 偏防御，负值 = Call 更贵 / 偏进攻）
    </div>

    {gap_banner}

    <div style="background:#e8f0fe;border-left:4px solid #1a73e8;padding:12px 16px;margin:16px 0;border-radius:4px">
      <div style="font-weight:bold;color:#1a237e;font-size:14px;margin-bottom:4px">🎯 核心结论（Key Takeaways）</div>
      <ul style="margin:4px 0 0 18px;padding:0;font-size:13px">{takeaways_html}</ul>
    </div>

    {holding_grid}

    <h2 style="font-size:16px;color:#263238;border-bottom:2px solid #eceff1;padding-bottom:4px;margin-top:22px">1. 异动雷达（Anomalies）</h2>
    <ul style="margin:8px 0 0 18px;padding:0;font-size:13px">{anom_html}</ul>

    <h2 style="font-size:16px;color:#263238;border-bottom:2px solid #eceff1;padding-bottom:4px;margin-top:22px">2. 市场信号总表（Signals）</h2>
    {_render_table(equity_rows, 'A 股宽基与成长（股指 + 核心 ETF）')}
    {_render_table(commodity_rows, '商品期权（★ 为持仓重点盯防）')}
    <div style="font-size:11px;color:#78909c;margin-top:6px">
      口径说明：「剩X天到期」指该近月期权合约距离到期的剩余天数；「历史X日」指用于计算历史分位的存档交易日总数（新接入品种如科创50/创业板需累积满 10 个交易日后才输出分位）；Skew/IV 为归一化偏度；Δ 为相对上一存档交易日的变化。
    </div>

    <h2 style="font-size:16px;color:#263238;border-bottom:2px solid #eceff1;padding-bottom:4px;margin-top:22px">3. 套利与结构机会（Relative Value）</h2>
    <ul style="margin:8px 0 0 18px;padding:0;font-size:13px">{rv_html}</ul>

    <h2 style="font-size:16px;color:#263238;border-bottom:2px solid #eceff1;padding-bottom:4px;margin-top:22px">4. 股票 &amp; 商品择时参考（Timing Playbook）</h2>
    <div style="background:#f9fafb;border:1px solid #e0e6ed;border-radius:6px;padding:12px 16px;margin-top:8px;font-size:13px">
      <div style="font-weight:bold;color:#1a237e;margin-bottom:4px">股票市场</div>
      <ul style="margin:4px 0 10px 18px;padding:0">{eq_timing_html}</ul>
      <div style="font-weight:bold;color:#e65100;margin-bottom:4px">商品市场</div>
      <ul style="margin:4px 0 0 18px;padding:0">{cmd_timing_html}</ul>
    </div>

    <p style="font-size:12px;color:#607d8b;margin-top:18px">
      附件包含全品种波动率微笑曲面图（<code>all_volatility_smiles.png</code>）与近远月 Skew 对比图（<code>all_skew_summary.png</code>，已修正正负号说明）。
    </p>
    <hr style="border:none;border-top:1px solid #eceff1;margin:14px 0">
    <div style="font-size:11px;color:#90a4ae">
      Generated by Volatility Smile Decision Pipeline · {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} UTC · 仅供参考，不构成投资建议
    </div>
  </div>
</body>
</html>"""
    return html_doc
