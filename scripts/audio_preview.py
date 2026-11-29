#!/usr/bin/env python3
"""Offline Static HTML/JS Audition Page Generators for unified `roblox-animation` (R2.A4.R1).

Generates lightweight, self-contained local audition browsers with ZERO external CDN/JS/tracking:
  - MUSIC_PREVIEW.html
  - SFX_PREVIEW.html (paged + lazy audio loading + integrated User Meme Pack tab)
  - MEME_SFX_PREVIEW.html (private diagnostic/audition-only view clearly labeled NOT release-approved)

Security & Honesty:
  - Escapes all user/external metadata via `html.escape` / JSON-safe script blocks.
  - Only binds `<audio>` src for strictly validated playable local files; corrupt/missing/blocked files
    have playback disabled with explicit reason.
  - Enforces one-at-a-time playback (stops prior `<audio>` before playing next), lazy `preload="none"`.
  - Uses local `file://` URLs or safe relative paths for loopback serving; never embeds raw copyrighted binaries.
"""
import html
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote


def _safe_file_url(path_str: Optional[str], base_dir: Optional[Path] = None) -> str:
    if not path_str:
        return ''
    p = Path(path_str)
    if not p.is_file():
        return ''
    if base_dir is not None:
        try:
            rel = os.path.relpath(str(p.resolve()), str(Path(base_dir).resolve()))
            if not rel.startswith('..'):
                return '/'.join(quote(part) for part in Path(rel).parts)
        except Exception:
            pass
    return 'file://' + quote(str(p.resolve()))


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace('</', '<\\/').replace('<!--', '<\\!--')


_COMMON_CSS = """
:root { --bg:#0f131b; --card:#171d29; --line:#273144; --fg:#e8eef9; --muted:#93a4be;
        --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; --acc:#38bdf8; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
       background:var(--bg); color:var(--fg); font-size:14px; line-height:1.4; }
header { padding:16px 20px; border-bottom:1px solid var(--line); background:#131823; }
header h1 { margin:0 0 6px; font-size:18px; }
header .sub { color:var(--muted); font-size:12px; }
.banner { margin:12px 20px 0; padding:10px 14px; border-radius:8px; border:1px solid var(--warn);
          background:rgba(245,158,11,0.12); color:#fde68a; font-size:13px; }
.stats { display:flex; flex-wrap:wrap; gap:8px; padding:12px 20px; }
.pill { background:var(--card); border:1px solid var(--line); border-radius:999px;
        padding:4px 10px; font-size:12px; color:var(--fg); }
.pill.ok { border-color:var(--ok); color:#86efac; }
.pill.warn { border-color:var(--warn); color:#fde68a; }
.pill.bad { border-color:var(--bad); color:#fca5a5; }
.controls { display:flex; flex-wrap:wrap; gap:8px; padding:10px 20px; border-bottom:1px solid var(--line);
            position:sticky; top:0; background:#131823; z-index:10; align-items:center; }
input, select, button { background:var(--card); color:var(--fg); border:1px solid var(--line);
                        border-radius:6px; padding:6px 10px; font-size:13px; }
button { cursor:pointer; }
button:hover { border-color:var(--acc); }
button.active { background:var(--acc); color:#0b1120; border-color:var(--acc); font-weight:600; }
.tabs { display:flex; gap:8px; padding:10px 20px 0; }
.grid { padding:14px 20px; display:grid; grid-template-columns:repeat(auto-fill,minmax(360px,1fr)); gap:12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px;
        display:flex; flex-direction:column; gap:6px; }
.card.disabled { opacity:0.72; border-color:#4b232a; }
.row { display:flex; justify-content:space-between; align-items:center; gap:8px; }
.id { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:var(--acc); font-weight:600; }
.title { font-weight:600; font-size:14px; word-break:break-word; }
.meta { font-size:12px; color:var(--muted); display:flex; flex-wrap:wrap; gap:6px; }
.tag { font-size:11px; padding:2px 6px; border-radius:4px; background:#20293b; color:#cbd5e1; }
.tag.ok { background:rgba(34,197,94,0.16); color:#86efac; }
.tag.warn { background:rgba(245,158,11,0.18); color:#fde68a; }
.tag.bad { background:rgba(239,68,68,0.18); color:#fca5a5; }
audio { width:100%; height:32px; }
.pager { display:flex; justify-content:center; align-items:center; gap:10px; padding:16px 20px 28px; }
a { color:var(--acc); text-decoration:none; }
a:hover { text-decoration:underline; }
.reason { font-size:12px; color:#fca5a5; background:rgba(239,68,68,0.10); padding:6px 8px; border-radius:6px; }
.smallbtn { padding:3px 7px; font-size:11px; }
"""


def generate_music_preview_html(
    inventory_doc: Dict[str, Any],
    out_html: Path,
    base_dir: Optional[Path] = None,
) -> Path:
    """Generate offline MUSIC_PREVIEW.html with search, BPM/mood/vocal/status filters and real local audio."""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    summary = inventory_doc.get('summary') or {}
    records = inventory_doc.get('records') or []
    items = []
    for r in records:
        playable = bool(r.get('local_playable') and r.get('local_path') and Path(r['local_path']).is_file())
        items.append({
            'id': str(r.get('track_id', '')),
            'composition_id': str(r.get('composition_id') or r.get('track_id', '')),
            'version_id': str(r.get('version_id') or 'original'),
            'title': str(r.get('title', '')),
            'artist': str(r.get('artist', '')),
            'category': str(r.get('category', '')),
            'origin': str(r.get('origin', '')),
            'instrumental': bool(r.get('instrumental', False)),
            'vocals': str(r.get('vocals', 'unknown')),
            'bpm': r.get('detected_bpm') or r.get('catalog_bpm'),
            'bpm_conf': r.get('bpm_confidence'),
            'mood': str(r.get('mood', '')),
            'energy': str(r.get('energy', '')),
            'duration_s': r.get('duration_s'),
            'status': str(r.get('status', 'UNKNOWN')),
            'rights_status': str(r.get('rights_status', 'UNKNOWN')),
            'license': str(r.get('license_name', '')),
            'official_url': str(r.get('official_page_url', '')),
            'attribution': str(r.get('attribution', '')),
            'tags': list(r.get('tags') or []),
            'playable': playable,
            'audio_url': _safe_file_url(r.get('local_path'), base_dir=base_dir) if playable else '',
            'reason': str(r.get('reason') or ''),
        })

    doc_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Roblox Animation — Offline Music Library Audition</title>
<style>{_COMMON_CSS}</style>
</head>
<body>
<header>
  <h1>Offline Music Library Audition (R2.A4.R1)</h1>
  <div class="sub">Generated UTC: {html.escape(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))} | Local files only (zero CDN/tracking) | Subjective listening sign-off: HUMAN_REVIEW_PENDING</div>
</header>
<div class="stats">
  <span class="pill ok">External Ready Compositions: {int(summary.get('distinct_external_ready_compositions', 0))} / 50</span>
  <span class="pill">Total External Variants Ready: {int(summary.get('external_variants_ready', 0))}</span>
  <span class="pill">Procedural Ready (excluded from 50): {int(summary.get('procedural_ready', 0))}</span>
  <span class="pill warn">Catalog Only / Missing: {int(summary.get('catalog_only_count', 0))}</span>
  <span class="pill bad">Rejected / Rights Blocked: {int(summary.get('rejected_or_blocked_count', 0))}</span>
</div>
<div class="controls">
  <input id="q" placeholder="Search title, artist, tag, ID..." style="min-width:220px"/>
  <select id="cat"><option value="">All Categories</option></select>
  <select id="inst">
    <option value="">All Vocal/Inst</option>
    <option value="true">Instrumental / Vocal-Free</option>
    <option value="false">Has Vocals</option>
  </select>
  <select id="stat"><option value="">All Status</option></select>
  <select id="bpmRange">
    <option value="">Any BPM</option>
    <option value="slow">&lt; 105 BPM</option>
    <option value="mid">105 - 135 BPM</option>
    <option value="fast">&gt; 135 BPM</option>
  </select>
  <label><input type="checkbox" id="readyOnly"/> Playable Ready Only</label>
  <span id="count" class="sub"></span>
</div>
<div id="grid" class="grid"></div>
<script>
const ITEMS = {_safe_json_for_script(items)};
const STORE_KEY = 'rbx_music_prefs_v1';
let prefs = {{}}; try {{ prefs = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}'); }} catch(e) {{}}
function savePrefs() {{ try {{ localStorage.setItem(STORE_KEY, JSON.stringify(prefs)); }} catch(e) {{}} }}
function esc(s) {{ return String(s||'').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
const catSel = document.getElementById('cat');
[...new Set(ITEMS.map(x => x.category).filter(Boolean))].sort().forEach(c => {{
  const o = document.createElement('option'); o.value = c; o.textContent = c; catSel.appendChild(o);
}});
const statSel = document.getElementById('stat');
[...new Set(ITEMS.map(x => x.status).filter(Boolean))].sort().forEach(s => {{
  const o = document.createElement('option'); o.value = s; o.textContent = s; statSel.appendChild(o);
}});
let currentAudio = null;
document.addEventListener('play', ev => {{
  if (ev.target && ev.target.tagName === 'AUDIO') {{
    if (currentAudio && currentAudio !== ev.target) currentAudio.pause();
    currentAudio = ev.target;
  }}
}}, true);
function copyId(id) {{ navigator.clipboard && navigator.clipboard.writeText(id); }}
function togglePref(id, key) {{
  prefs[id] = prefs[id] || {{}}; prefs[id][key] = !prefs[id][key]; savePrefs(); render();
}}
function render() {{
  const q = document.getElementById('q').value.trim().toLowerCase();
  const cat = catSel.value;
  const inst = document.getElementById('inst').value;
  const st = statSel.value;
  const br = document.getElementById('bpmRange').value;
  const ro = document.getElementById('readyOnly').checked;
  const fil = ITEMS.filter(x => {{
    if (cat && x.category !== cat) return false;
    if (inst === 'true' && !x.instrumental) return false;
    if (inst === 'false' && x.instrumental) return false;
    if (st && x.status !== st) return false;
    if (ro && !x.playable) return false;
    if (br && x.bpm) {{
      if (br === 'slow' && x.bpm >= 105) return false;
      if (br === 'mid' && (x.bpm < 105 || x.bpm > 135)) return false;
      if (br === 'fast' && x.bpm <= 135) return false;
    }}
    if (q) {{
      const blob = (x.id+' '+x.title+' '+x.artist+' '+x.category+' '+x.mood+' '+(x.tags||[]).join(' ')).toLowerCase();
      if (!blob.includes(q)) return false;
    }}
    return true;
  }});
  document.getElementById('count').textContent = `Showing ${{fil.length}} / ${{ITEMS.length}} tracks`;
  const grid = document.getElementById('grid');
  grid.innerHTML = fil.map(x => {{
    const p = prefs[x.id] || {{}};
    const stCls = x.status.startsWith('READY') ? 'ok' : (x.status.includes('BLOCKED') || x.status.includes('CORRUPT') ? 'bad' : 'warn');
    const audioEl = x.playable
      ? `<audio controls preload="none" src="${{esc(x.audio_url)}}"></audio>`
      : `<div class="reason">Playback unavailable: ${{esc(x.reason || x.status)}}</div>`;
    const linkEl = x.official_url ? `<a href="${{esc(x.official_url)}}" target="_blank" rel="noopener">Official Page</a>` : '';
    return `<div class="card ${{x.playable ? '' : 'disabled'}}">
      <div class="row">
        <span class="id">${{esc(x.id)}}</span>
        <div>
          <button class="smallbtn" onclick="copyId('${{esc(x.id)}}')">Copy ID</button>
          <button class="smallbtn ${{p.fav?'active':''}}" onclick="togglePref('${{esc(x.id)}}','fav')">&#9733;</button>
          <button class="smallbtn ${{p.excl?'active':''}}" onclick="togglePref('${{esc(x.id)}}','excl')">Exclude</button>
        </div>
      </div>
      <div class="title">${{esc(x.artist)}} — ${{esc(x.title)}}</div>
      <div class="meta">
        <span class="tag ${{stCls}}">${{esc(x.status)}}</span>
        <span class="tag">${{esc(x.category)}}</span>
        <span class="tag">${{x.instrumental ? 'Instrumental' : 'Vocals: '+esc(x.vocals)}}</span>
        <span class="tag">${{x.bpm ? x.bpm+' BPM' : 'BPM ?'}}</span>
        <span class="tag">${{x.duration_s ? x.duration_s+'s' : '?'}}</span>
        <span class="tag">${{esc(x.origin)}}</span>
      </div>
      <div class="meta">Comp: ${{esc(x.composition_id)}} (${{esc(x.version_id)}}) | License: ${{esc(x.license)}} ${{linkEl}}</div>
      ${{audioEl}}
    </div>`;
  }}).join('');
}}
['q','cat','inst','stat','bpmRange','readyOnly'].forEach(id => document.getElementById(id).addEventListener('input', render));
render();
</script>
</body>
</html>
"""
    out_p.write_text(doc_html, encoding='utf8')
    return out_p


def _meme_items_for_ui(meme_inventory: Optional[Dict[str, Any]], base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    if not meme_inventory:
        return []
    out = []
    for r in meme_inventory.get('records') or []:
        playable = bool(r.get('decode_ok') and r.get('local_path') and Path(r['local_path']).is_file())
        out.append({
            'id': str(r.get('id', '')),
            'name': str(r.get('display_name') or r.get('filename') or ''),
            'rel_path': str(r.get('rel_path', '')),
            'category': str(r.get('pack_category', '')),
            'duration_s': r.get('actual_duration_s') if r.get('actual_duration_s') is not None else r.get('csv_duration_s'),
            'peak_db': r.get('peak_db'),
            'rms_db': r.get('rms_db'),
            'status': str(r.get('status', 'IMPORTED_UNVERIFIED')),
            'rights_status': str(r.get('rights_status', 'RIGHTS_UNVERIFIED')),
            'promoted': bool(r.get('promoted_to_production', False)),
            'decode_ok': bool(r.get('decode_ok', False)),
            'decode_error': str(r.get('decode_error') or ''),
            'content_flags': list(r.get('content_flags') or []),
            'semantic_tags': list(r.get('semantic_tags') or []),
            'suggested_usage': str(r.get('suggested_usage') or ''),
            'source_url': str(r.get('source_url') or ''),
            'discovery_label': str(r.get('discovery_label') or ''),
            'sha256_short': str(r.get('sha256', ''))[:16],
            'playable': playable,
            'audio_url': _safe_file_url(r.get('local_path'), base_dir=base_dir) if playable else '',
            'reason': str(r.get('rights_reason') or r.get('decode_error') or ''),
        })
    return out


def generate_meme_preview_html(
    meme_inventory: Dict[str, Any],
    out_html: Path,
    base_dir: Optional[Path] = None,
) -> Path:
    """Generate offline private MEME_SFX_PREVIEW.html clearly labeled NOT approved for publication."""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    items = _meme_items_for_ui(meme_inventory, base_dir=base_dir)
    n_tot = len(items)
    n_dec = sum(1 for x in items if x['decode_ok'])
    n_fail = sum(1 for x in items if not x['decode_ok'])
    n_prom = sum(1 for x in items if x['promoted'])
    n_blk = sum(1 for x in items if not x['promoted'])

    doc_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>User Meme SFX Pack — Private Local Audition (NOT Release Approved)</title>
<style>{_COMMON_CSS}</style>
</head>
<body>
<header>
  <h1>User-Supplied Roblox Viral Meme Pack — Private Diagnostic Audition</h1>
  <div class="sub">Generated UTC: {html.escape(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))} | Source: Local user ZIP intake (never redistributed or served publicly)</div>
</header>
<div class="banner">
  <strong>PRIVATE AUDITION ONLY — NOT APPROVED FOR PUBLICATION:</strong> All 50 records originate from Myinstants with unverified/third-party rights. Items with unverified or blocked rights are excluded from normal production selection until verified rights clearance and explicit promotion. Corrupt files have playback disabled.
</div>
<div class="stats">
  <span class="pill">Total Pack Records: {n_tot}</span>
  <span class="pill ok">Strict Decode Valid (Private Playable): {n_dec}</span>
  <span class="pill bad">Strict Decode Failed: {n_fail}</span>
  <span class="pill ok">Rights-Cleared &amp; Promoted: {n_prom}</span>
  <span class="pill warn">Not Cleared / Audition-Only: {n_blk}</span>
</div>
<div class="controls">
  <input id="q" placeholder="Search name, tag, ID, path..." style="min-width:220px"/>
  <select id="cat"><option value="">All Pack Categories</option></select>
  <select id="rst"><option value="">All Rights Status</option></select>
  <select id="cflag">
    <option value="">All Content Flags</option>
    <option value="clean">No Content Warnings</option>
    <option value="flagged">Has Content Flag</option>
  </select>
  <label><input type="checkbox" id="approvedOnly"/> Approved/Promoted Only</label>
  <span id="count" class="sub"></span>
</div>
<div id="grid" class="grid"></div>
<script>
const ITEMS = {_safe_json_for_script(items)};
const STORE_KEY = 'rbx_meme_prefs_v1';
let prefs = {{}}; try {{ prefs = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}'); }} catch(e) {{}}
function savePrefs() {{ try {{ localStorage.setItem(STORE_KEY, JSON.stringify(prefs)); }} catch(e) {{}} }}
function esc(s) {{ return String(s||'').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
const catSel = document.getElementById('cat');
[...new Set(ITEMS.map(x => x.category).filter(Boolean))].sort().forEach(c => {{
  const o = document.createElement('option'); o.value = c; o.textContent = c; catSel.appendChild(o);
}});
const rSel = document.getElementById('rst');
[...new Set(ITEMS.map(x => x.rights_status).filter(Boolean))].sort().forEach(s => {{
  const o = document.createElement('option'); o.value = s; o.textContent = s; rSel.appendChild(o);
}});
let currentAudio = null;
document.addEventListener('play', ev => {{
  if (ev.target && ev.target.tagName === 'AUDIO') {{
    if (currentAudio && currentAudio !== ev.target) currentAudio.pause();
    currentAudio = ev.target;
  }}
}}, true);
function copyId(id) {{ navigator.clipboard && navigator.clipboard.writeText(id); }}
function togglePref(id, key) {{
  prefs[id] = prefs[id] || {{}}; prefs[id][key] = !prefs[id][key]; savePrefs(); render();
}}
function render() {{
  const q = document.getElementById('q').value.trim().toLowerCase();
  const cat = catSel.value;
  const rst = rSel.value;
  const cf = document.getElementById('cflag').value;
  const ao = document.getElementById('approvedOnly').checked;
  const fil = ITEMS.filter(x => {{
    if (cat && x.category !== cat) return false;
    if (rst && x.rights_status !== rst) return false;
    if (ao && !x.promoted) return false;
    if (cf === 'clean' && (x.content_flags||[]).length > 0) return false;
    if (cf === 'flagged' && (x.content_flags||[]).length === 0) return false;
    if (q) {{
      const blob = (x.id+' '+x.name+' '+x.rel_path+' '+x.suggested_usage+' '+(x.semantic_tags||[]).join(' ')).toLowerCase();
      if (!blob.includes(q)) return false;
    }}
    return true;
  }});
  document.getElementById('count').textContent = `Showing ${{fil.length}} / ${{ITEMS.length}} meme clips`;
  document.getElementById('grid').innerHTML = fil.map(x => {{
    const p = prefs[x.id] || {{}};
    const stCls = x.promoted ? 'ok' : (!x.decode_ok ? 'bad' : 'warn');
    const audioEl = x.playable
      ? `<audio controls preload="none" src="${{esc(x.audio_url)}}"></audio><div class="sub">Private diagnostic preview only — not cleared for public video</div>`
      : `<div class="reason">Playback disabled (${{esc(x.status)}}): ${{esc(x.decode_error || x.reason)}}</div>`;
    const flags = (x.content_flags||[]).map(f => `<span class="tag bad">${{esc(f)}}</span>`).join('');
    return `<div class="card ${{x.playable ? '' : 'disabled'}}">
      <div class="row">
        <span class="id">${{esc(x.id)}}</span>
        <div>
          <button class="smallbtn" onclick="copyId('${{esc(x.id)}}')">Copy ID</button>
          <button class="smallbtn ${{p.fav?'active':''}}" onclick="togglePref('${{esc(x.id)}}','fav')">&#9733;</button>
          <button class="smallbtn ${{p.excl?'active':''}}" onclick="togglePref('${{esc(x.id)}}','excl')">Exclude</button>
        </div>
      </div>
      <div class="title">${{esc(x.name)}} <span class="sub">(${{esc(x.rel_path)}})</span></div>
      <div class="meta">
        <span class="tag ${{stCls}}">${{esc(x.status)}}</span>
        <span class="tag bad">${{esc(x.rights_status)}}</span>
        <span class="tag">${{esc(x.category)}}</span>
        <span class="tag">${{x.duration_s != null ? x.duration_s+'s' : '?'}}</span>
        <span class="tag">Peak: ${{x.peak_db != null ? x.peak_db+' dB' : '?'}}</span>
        ${{flags}}
      </div>
      <div class="meta">Suggested: ${{esc(x.suggested_usage)}} | SHA: ${{esc(x.sha256_short)}} | <a href="${{esc(x.source_url)}}" target="_blank" rel="noopener">Source</a></div>
      ${{audioEl}}
    </div>`;
  }}).join('');
}}
['q','cat','rst','cflag','approvedOnly'].forEach(id => document.getElementById(id).addEventListener('input', render));
render();
</script>
</body>
</html>
"""
    out_p.write_text(doc_html, encoding='utf8')
    return out_p


def generate_sfx_preview_html(
    sfx_inventory: Dict[str, Any],
    out_html: Path,
    meme_inventory: Optional[Dict[str, Any]] = None,
    base_dir: Optional[Path] = None,
    page_size: int = 40,
) -> Path:
    """Generate paged, lazy-loading offline SFX_PREVIEW.html with integrated User Meme Pack tab."""
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    summary = sfx_inventory.get('summary') or {}
    base_items = []
    for r in sfx_inventory.get('records') or []:
        playable = bool(r.get('local_path') and Path(r['local_path']).is_file() and str(r.get('status', '')).startswith('READY'))
        base_items.append({
            'id': str(r.get('id', '')),
            'name': str(r.get('name') or r.get('semantic_event') or ''),
            'pack_id': str(r.get('pack_id', '')),
            'category': str(r.get('category', '')),
            'license': str(r.get('license', '')),
            'source_kind': str(r.get('source_kind', '')),
            'status': str(r.get('status', '')),
            'duration_s': r.get('duration_s'),
            'onset_s': r.get('onset_s'),
            'peak_db': r.get('peak_db'),
            'tags': list(r.get('tags') or [])[:12],
            'playable': playable,
            'audio_url': _safe_file_url(r.get('local_path'), base_dir=base_dir) if playable else '',
            'reason': str(r.get('reason') or ('procedural (rendered on demand)' if r.get('source_kind') == 'procedural_builtin' and not playable else '')),
        })
    meme_items = _meme_items_for_ui(meme_inventory, base_dir=base_dir)

    doc_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Roblox Animation — Offline SFX Library &amp; User Meme Pack Audition</title>
<style>{_COMMON_CSS}</style>
</head>
<body>
<header>
  <h1>Offline SFX Library &amp; User Meme Pack Audition (R2.A4.R1)</h1>
  <div class="sub">Generated UTC: {html.escape(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))} | Paged &amp; lazy-loaded (one audio plays at a time, zero CDN)</div>
</header>
<div class="stats">
  <span class="pill ok">Unique Renderable Cleared SFX: {int(summary.get('unique_renderable_rights_cleared', 0))} (Target &gt;= 1000)</span>
  <span class="pill">External Verified: {int((summary.get('status_counts') or {}).get('READY_LOCAL_VERIFIED', 0))}</span>
  <span class="pill">Procedural Verified: {int((summary.get('status_counts') or {}).get('READY_PROCEDURAL_VERIFIED', 0))}</span>
  <span class="pill warn">User Meme Pack (Separate Intake): {len(meme_items)}</span>
</div>
<div class="tabs">
  <button id="tabBase" class="active" onclick="setTab('base')">Verified Production SFX ({len(base_items)})</button>
  <button id="tabMeme" onclick="setTab('meme')">User Meme Pack — Private Audition ({len(meme_items)})</button>
</div>
<div class="controls">
  <input id="q" placeholder="Search ID, name, tag..." style="min-width:220px"/>
  <select id="cat"><option value="">All Categories</option></select>
  <select id="pack"><option value="">All Packs / License</option></select>
  <select id="dur">
    <option value="">Any Length</option>
    <option value="short">Short (&lt;= 1.5s)</option>
    <option value="med">Medium (1.5 - 5s)</option>
    <option value="long">Long (&gt; 5s)</option>
  </select>
  <label><input type="checkbox" id="playableOnly"/> Playable Files Only</label>
  <span id="count" class="sub"></span>
</div>
<div id="memeWarn" class="banner" style="display:none">
  <strong>PRIVATE AUDITION ONLY:</strong> Unverified meme pack items are strictly excluded from publishable video rendering unless rights-cleared and promoted.
</div>
<div id="grid" class="grid"></div>
<div class="pager">
  <button onclick="prevPage()">Prev</button>
  <span id="pageInfo"></span>
  <button onclick="nextPage()">Next</button>
</div>
<script>
const BASE_ITEMS = {_safe_json_for_script(base_items)};
const MEME_ITEMS = {_safe_json_for_script(meme_items)};
const PAGE_SIZE = {int(page_size)};
let tab = 'base', page = 1, filtered = [];
let currentAudio = null;
document.addEventListener('play', ev => {{
  if (ev.target && ev.target.tagName === 'AUDIO') {{
    if (currentAudio && currentAudio !== ev.target) currentAudio.pause();
    currentAudio = ev.target;
  }}
}}, true);
function esc(s) {{ return String(s||'').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function copyId(id) {{ navigator.clipboard && navigator.clipboard.writeText(id); }}
function populateFilters() {{
  const src = tab === 'base' ? BASE_ITEMS : MEME_ITEMS;
  const catSel = document.getElementById('cat');
  catSel.innerHTML = '<option value="">All Categories</option>';
  [...new Set(src.map(x => x.category).filter(Boolean))].sort().forEach(c => {{
    const o = document.createElement('option'); o.value = c; o.textContent = c; catSel.appendChild(o);
  }});
  const pkSel = document.getElementById('pack');
  pkSel.innerHTML = '<option value="">All Packs / Status</option>';
  const vals = tab === 'base' ? src.map(x => x.pack_id) : src.map(x => x.rights_status);
  [...new Set(vals.filter(Boolean))].sort().forEach(v => {{
    const o = document.createElement('option'); o.value = v; o.textContent = v; pkSel.appendChild(o);
  }});
}}
function setTab(t) {{
  if (currentAudio) {{ currentAudio.pause(); currentAudio = null; }}
  tab = t; page = 1;
  document.getElementById('tabBase').className = t === 'base' ? 'active' : '';
  document.getElementById('tabMeme').className = t === 'meme' ? 'active' : '';
  document.getElementById('memeWarn').style.display = t === 'meme' ? 'block' : 'none';
  populateFilters(); applyFilter();
}}
function applyFilter() {{
  const src = tab === 'base' ? BASE_ITEMS : MEME_ITEMS;
  const q = document.getElementById('q').value.trim().toLowerCase();
  const cat = document.getElementById('cat').value;
  const pk = document.getElementById('pack').value;
  const d = document.getElementById('dur').value;
  const po = document.getElementById('playableOnly').checked;
  filtered = src.filter(x => {{
    if (cat && x.category !== cat) return false;
    if (pk && (tab === 'base' ? x.pack_id !== pk : x.rights_status !== pk)) return false;
    if (po && !x.playable) return false;
    if (d && x.duration_s != null) {{
      if (d === 'short' && x.duration_s > 1.5) return false;
      if (d === 'med' && (x.duration_s <= 1.5 || x.duration_s > 5.0)) return false;
      if (d === 'long' && x.duration_s <= 5.0) return false;
    }}
    if (q) {{
      const tags = (x.tags || x.semantic_tags || []).join(' ');
      const blob = (x.id+' '+x.name+' '+x.category+' '+tags+' '+(x.license||'')).toLowerCase();
      if (!blob.includes(q)) return false;
    }}
    return true;
  }});
  page = 1; renderPage();
}}
function renderPage() {{
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  page = Math.max(1, Math.min(page, pages));
  const slice = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  document.getElementById('count').textContent = `Showing ${{filtered.length}} items`;
  document.getElementById('pageInfo').textContent = `Page ${{page}} / ${{pages}}`;
  document.getElementById('grid').innerHTML = slice.map(x => {{
    const stCls = (x.status||'').startsWith('READY') ? 'ok' : ((x.status||'').includes('FAIL') || (x.status||'').includes('BLOCK') ? 'bad' : 'warn');
    const audioEl = x.playable
      ? `<audio controls preload="none" src="${{esc(x.audio_url)}}"></audio>`
      : `<div class="reason">${{esc(x.reason || x.status)}}</div>`;
    return `<div class="card ${{x.playable ? '' : 'disabled'}}">
      <div class="row"><span class="id">${{esc(x.id)}}</span><button class="smallbtn" onclick="copyId('${{esc(x.id)}}')">Copy ID</button></div>
      <div class="title">${{esc(x.name)}}</div>
      <div class="meta">
        <span class="tag ${{stCls}}">${{esc(x.status)}}</span>
        <span class="tag">${{esc(x.category)}}</span>
        <span class="tag">${{x.duration_s != null ? x.duration_s+'s' : '?'}}</span>
        <span class="tag">${{esc(tab === 'base' ? x.license : x.rights_status)}}</span>
      </div>
      ${{audioEl}}
    </div>`;
  }}).join('');
}}
function prevPage() {{ page--; renderPage(); }}
function nextPage() {{ page++; renderPage(); }}
['q','cat','pack','dur','playableOnly'].forEach(id => document.getElementById(id).addEventListener('input', applyFilter));
populateFilters(); applyFilter();
</script>
</body>
</html>
"""
    out_p.write_text(doc_html, encoding='utf8')
    return out_p
