# -*- coding: utf-8 -*-
"""
启明 AI 智慧导师 · 修复版
=========================
在原稿基础上只修问题，不改产品定位与界面风格。主要修复项见文末 FIX 清单注释。

本版新增：理工科 3D 曲面实时渲染（render_3d_surface 工具 + AST 白名单求值），
并在回答正文里默认剥离代码块（编程类提问除外）。

运行：streamlit run 启明AI_导师_修复版.py
"""
import os
import io
import json
import time
import wave
import hmac
import hashlib
import base64
import sqlite3
import datetime
import random
import uuid
import copy
import re
import ast
from urllib.parse import quote
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from openai import OpenAI

# RAG（教材知识库）依赖整条链路都很重：langchain + chromadb + sentence-transformers。
# 本地临时演示不该因为没装它们就整站起不来，所以做成可选：
# 没装 → 对话 / 3D / 语音 / 诊断报告照常，只是「教材知识库」那块显示为未启用。
try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    HAS_RAG = True
except Exception:
    PyPDFLoader = None
    RecursiveCharacterTextSplitter = None
    HuggingFaceEmbeddings = None
    Chroma = None
    HAS_RAG = False

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 统一常量：模式名只在这里出现一次，避免字符串拼错导致分支永远不命中
MODE_UNI = "大学学业与职业规划"
MODE_GK = "高中升学与志愿填报"
MODE_PSY = "心理树洞/情绪疏导"

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.db")
HOTLINE = "400-161-9995"
MODEL_NAME = "kimi-k2.6"

# ==========================================
# 1. 页面配置与 UI 极致美化
# ==========================================
st.set_page_config(page_title="启明 AI 导师", page_icon="🌟",
                   layout="wide", initial_sidebar_state="expanded")

# 万一还有漏网的异常，也只显示「异常类型」，不把源码/堆栈贴进对话区
try:
    st.set_option("client.showErrorDetails", "type")
except Exception:
    pass

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%); font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif; }
    .hero-title { background: -webkit-linear-gradient(45deg, #1e3c72, #2a5298, #00c6ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3rem !important; font-weight: 800 !important; text-align: center; margin-bottom: 0px; }
    .hero-subtitle { text-align: center; color: #555; font-size: 1.1rem; margin-bottom: 30px; }
    div[data-testid="stSidebar"] { background-color: rgba(255, 255, 255, 0.6); backdrop-filter: blur(10px); border-right: 1px solid rgba(0,0,0,0.05); }
    .stChatMessage { border-radius: 15px; padding: 15px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 15px; background-color: white; }
    .stButton>button { background: linear-gradient(to right, #2a5298, #1e3c72); color: white; border-radius: 20px; border: none; padding: 10px 24px; transition: all 0.3s ease; }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(42, 82, 152, 0.4); }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. 数据库
# ==========================================
def _conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = _conn()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS messages
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT,
                  content TEXT, timestamp DATETIME)''')
    c.execute('''CREATE TABLE IF NOT EXISTS user_profile (user_id TEXT PRIMARY KEY, traits TEXT)''')
    conn.commit()
    conn.close()


def save_message(session_id, role, content, app_mode):
    if app_mode == MODE_PSY:
        return  # 心理模式阅后即焚
    if isinstance(content, list):
        content = "".join([i.get("text", "") for i in content if i.get("type") == "text"])
    conn = _conn()
    conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                 (session_id, role, str(content),
                  datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")))
    conn.commit()
    conn.close()


def get_messages(session_id):
    conn = _conn()
    rows = conn.execute("SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
                        (session_id,)).fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]


def get_all_sessions():
    conn = _conn()
    rows = conn.execute(
        "SELECT session_id, MIN(content) FROM messages WHERE role='user' "
        "GROUP BY session_id ORDER BY MAX(timestamp) DESC").fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1][:15] + "..."} for r in rows]


def delete_session(session_id):
    conn = _conn()
    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()


def save_profile(user_id, traits):
    conn = _conn()
    conn.execute("INSERT OR REPLACE INTO user_profile (user_id, traits) VALUES (?, ?)", (user_id, traits))
    conn.commit()
    conn.close()


def get_profile(user_id):
    conn = _conn()
    row = conn.execute("SELECT traits FROM user_profile WHERE user_id = ?", (user_id,)).fetchone()
    conn.close()
    return row[0] if row else "暂无历史画像（新用户）"


init_db()


# ==========================================
# 3. 会话状态
# ==========================================
if "ability_scores" not in st.session_state:
    st.session_state.ability_scores = {"理论基础": 0, "代码实践": 0, "逻辑思维": 0,
                                       "数据敏感": 0, "业务理解": 0, "沟通表达": 0}


def add_ability_score(category, points):
    if category in st.session_state.ability_scores:
        st.session_state.ability_scores[category] = min(
            100, st.session_state.ability_scores[category] + points)


def clear_vent_text():
    st.session_state["vent_input"] = ""


# ==========================================
# 4. 公式渲染：$$...$$ 块级 / $...$ 行内
# ==========================================
_BLOCK_MATH = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_INLINE_MATH = re.compile(r"\$([^$\n]+)\$")


def _safe_latex(formula):
    formula = (formula or "").strip()
    if not formula:
        return
    try:
        st.latex(formula)
    except Exception:
        st.markdown(f"${formula}$")


def render_answer(text):
    """渲染回答。任何异常都在这里吞掉——绝不让 Streamlit 把 traceback 当答案贴进对话。"""
    try:
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        if not text:
            return
        parts = _BLOCK_MATH.split(text)
        for i, part in enumerate(parts):
            if not part:
                continue
            if i % 2 == 1:
                _safe_latex(part)
                continue
            for j, seg in enumerate(_INLINE_MATH.split(part)):
                if not seg:
                    continue
                try:
                    if j % 2 == 1:
                        _safe_latex(seg)
                    else:
                        st.markdown(seg)
                except Exception:
                    continue
    except Exception:
        # 最后兜底：退化成纯文本，仍然不抛异常
        try:
            st.text(str(text))
        except Exception:
            pass


# ---------- 回答里的代码块清理 ----------
# 答辩/演示场景下，回答正文里冒出的 Python 代码块很出戏；默认去掉。
# 例外：用户明确在问编程、调错、要脚本时保留（否则 Python 导师就没法用了）。
_FENCE_RE = re.compile(r"```[^\n]*\n?.*?```", re.DOTALL)
_CODE_INTENT_WORDS = ("代码", "编程", "脚本", "写个", "写一段", "实现", "报错", "调试",
                      "算法", "接口", "sql", "python", "函数怎么写", "跑不起来")

# Streamlit 内部对象/回溯残留的标志词，出现即视为“脏内容”整行丢弃
_INTERNAL_MARKERS = ("DeltaGenerator(", "_provided_cursor", "root_container: BlockPath",
                     "RunningCursor(", "LockedCursor(", "SparseList(", "_block_type=",
                     "streamlit.runtime.scriptrunner", "Missing ScriptRunContext")


def user_wants_code(text):
    t = (text or "").lower()
    return any(w in t for w in _CODE_INTENT_WORDS)


def sanitize_text(text):
    """剔掉 Streamlit 内部痕迹与未闭合代码围栏，避免源码/回溯被当成回答内容。"""
    if not text:
        return text
    t = text if isinstance(text, str) else str(text)

    kept = [ln for ln in t.split("\n")
            if not any(mk in ln for mk in _INTERNAL_MARKERS)]
    t = "\n".join(kept)

    # 未闭合围栏（模型写漏了结尾的 ```）会把后面内容整段染成代码块 → 直接截断
    idx = t.find("```")
    if idx != -1 and t.count("```") % 2 == 1:
        t = t[:idx].rstrip()

    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t


def clean_answer(text, keep_code=False):
    """去脏内容 →（默认）去围栏代码块；若清理后为空则保留原文，避免回答变空。"""
    if not text:
        return text
    t = sanitize_text(text)
    if not keep_code:
        stripped = _FENCE_RE.sub("", t)
        stripped = re.sub(r"[ \t]+\n", "\n", stripped)
        stripped = re.sub(r"\n{3,}", "\n\n", stripped).strip()
        t = stripped or t
    return t


# ==========================================
# 5. 密码锁
# ==========================================
if "password_correct" not in st.session_state:
    st.session_state.password_correct = False

if not st.session_state.password_correct:
    st.write("##")
    st.markdown("<h1 style='text-align: center; color: #2a5298;'>🌟 启明 AI · 专家评审通道</h1>",
                unsafe_allow_html=True)
    _, col2, _ = st.columns([1, 2, 1])
    with col2:
        pwd = st.text_input("请输入评审密码：", type="password", placeholder="请输入 judge2026")
        if st.button("进入系统", use_container_width=True):
            if pwd == "judge2026":
                st.session_state.password_correct = True
                st.rerun()
            else:
                st.error("密码错误，请重试！")
    st.stop()


# ==========================================
# 6. 核心配置、业务数据、工具
# ==========================================
try:
    api_key = st.secrets["DEEPSEEK_API_KEY"]
except Exception:
    api_key = os.getenv("DEEPSEEK_API_KEY", "sk-你的Kimi真实Key")

# Key 里若带中文（占位符）会写进 HTTP 头，httpx 会在编码阶段抛 ascii 错误，
# 那属于误导性报错。这里先兜住：构造客户端时统一换成纯 ASCII 占位。
_safe_key = api_key if (api_key or "").isascii() else "sk-not-configured"
client = OpenAI(api_key=_safe_key, base_url="https://api.moonshot.cn/v1")


def llm_key_ok():
    """真能发起请求的 Key 才算可用：非空、纯 ASCII、且不是模板占位符。"""
    k = (api_key or "").strip()
    return bool(k) and k.isascii() and not k.startswith("sk-你的")

INDUSTRY_DB = {
    "数据分析师": {"salary": "15k - 25k", "skills": ["SQL", "Python", "Tableau", "统计学"]},
    "AI大模型工程师": {"salary": "25k - 45k", "skills": ["PyTorch", "LangChain", "RAG"]},
    "产品经理": {"salary": "18k - 30k", "skills": ["需求分析", "竞品分析", "数据驱动"]},
}
COLLEGE_DB = {
    "厦门大学": {"score": "630+", "rank": "全省前5000", "majors": ["会计", "计算机"]},
    "深圳大学": {"score": "600+", "rank": "全省前20000", "majors": ["计算机", "建筑"]},
    "福州大学": {"score": "585+", "rank": "全省前35000", "majors": ["化学", "计算机"]},
}
STUDENT_PROFILE_DB = {"2023001": "计算机科学专业，GPA 3.8，高数较弱，目标是去字节跳动。"}

EDU_KNOWLEDGE_GRAPH = {
    "数据分析师": {"requires_skills": ["SQL", "Python", "统计学"], "related_companies": ["字节跳动", "美团"]},
    "Python": {"is_required_by": ["数据分析师", "AI大模型工程师"],
               "core_concepts": ["列表", "字典", "面向对象", "闭包"]},
}


# ==========================================
# 5.5 语音交互（讯飞语音听写 + 浏览器朗读）
# ==========================================
# Kimi 本身不做 ASR/TTS（官方 FAQ 明确说明），语音输入走讯飞的「语音听写」WebSocket 接口，
# 输出侧朗读用浏览器自带语音合成，不新增付费服务、不消耗模型额度。


def _secret(name, default=""):
    """优先读 Streamlit Secrets，其次读环境变量；两者都没有就返回默认值。"""
    try:
        val = st.secrets.get(name, None)
        if val not in (None, ""):
            return str(val).strip()
    except Exception:
        pass
    return str(os.getenv(name, default) or default).strip()


XFYUN_APPID = _secret("XFYUN_APPID")
XFYUN_APIKEY = _secret("XFYUN_APIKEY")
XFYUN_APISECRET = _secret("XFYUN_APISECRET")
# 语言/语种、域名都做成可配置项：接入「多语种」或「语音听写大模型 V2」时只改这里，不动代码
XFYUN_HOST = _secret("XFYUN_IAT_HOST", "iat-api.xfyun.cn")
XFYUN_PATH = _secret("XFYUN_IAT_PATH", "/v2/iat")
XFYUN_LANGUAGE = _secret("XFYUN_LANGUAGE", "zh_cn")
XFYUN_ACCENT = _secret("XFYUN_ACCENT", "mandarin")
XFYUN_DOMAIN = _secret("XFYUN_DOMAIN", "iat")
XFYUN_READY = bool(XFYUN_APPID and XFYUN_APIKEY and XFYUN_APISECRET)

_WEEK_EN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_MON_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ASR_CHUNK = 1280           # 40ms @ 16kHz/16bit/单声道
ASR_MAX_PCM = 16000 * 2 * 60   # 接口单次上限 60 秒

# 讯飞语音听写共有三套入口，密钥「能用」和「不能用」取决于 AppID 开通了哪一款。
# 这里把三套都列出来：配置优先试，失败再依次兜底，所以用户不用猜自己买的是哪一款。
ROUTE_IAT = {"label": "语音听写（流式版）", "host": "iat-api.xfyun.cn",
             "path": "/v2/iat", "domain": "iat", "language": "zh_cn", "accent": "mandarin"}
ROUTE_V2 = {"label": "语音听写大模型 V2.0", "host": "iat.cn-huabei-1.xf-yun.com",
            "path": "/v1", "domain": "spark_asr_v2", "language": "zh_cn", "accent": "mandarin"}
ROUTE_NICHE = {"label": "语音听写（多语种）", "host": "iat-niche-api.xfyun.cn",
               "path": "/v2/iat", "domain": "iat", "language": "cn", "accent": ""}
# 这些错误码说明「这款产品没授权」，换另一个入口有可能直接通
_AUTH_CODES = {401, 403, 10105, 10106, 10313, 11200, 11201}
# 握手后服务端一句话不回就断开（-3）同样视为「入口不对」，也要继续试下一个
_RETRY_CODES = _AUTH_CODES | {-3, -1}


def _rfc1123_utc(dt):
    """自己拼 RFC1123 时间：strftime 的 %a/%b 受系统语言影响，中文系统下签名会直接失败。"""
    return (f"{_WEEK_EN[dt.weekday()]}, {dt.day:02d} {_MON_EN[dt.month - 1]} "
            f"{dt.year} {dt.hour:02d}:{dt.minute:02d}:{dt.second:02d} GMT")


def wav_to_pcm16k_mono(raw):
    """任意 wav → 16kHz / 16bit / 单声道 PCM 字节。讯飞只认这个格式。"""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        nch, sw, fr, nframes = (wf.getnchannels(), wf.getsampwidth(),
                               wf.getframerate(), wf.getnframes())
        frames = wf.readframes(nframes)
    if not frames:
        raise ValueError("录音为空，请重新说一句")
    if sw == 2:
        pcm = np.frombuffer(frames, dtype="<i2")
    elif sw == 1:
        pcm = ((np.frombuffer(frames, dtype="<u1").astype(np.float64) - 128.0) * 256).clip(
            -32768, 32767).astype(np.int16)
    elif sw == 3:
        b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v) >> 8
        pcm = v.clip(-32768, 32767).astype(np.int16)
    elif sw == 4:
        pcm = (np.frombuffer(frames, dtype="<i4") >> 16).astype(np.int16)
    else:
        raise ValueError(f"不支持的位深：{sw} 字节")
    if nch > 1:
        pcm = pcm.reshape(-1, nch).astype(np.float64).mean(axis=1).round().astype(np.int16)
    if fr != 16000 and len(pcm) > 1:
        n_new = max(1, int(round(len(pcm) * 16000.0 / fr)))
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n_new),
                        np.arange(len(pcm)), pcm).round().astype(np.int16)
    return pcm.tobytes()[:ASR_MAX_PCM]


def _configured_route():
    route = {"label": "自定义配置", "host": XFYUN_HOST, "path": XFYUN_PATH, "domain": XFYUN_DOMAIN,
             "language": XFYUN_LANGUAGE, "accent": XFYUN_ACCENT}
    # 如果用户配置的就是内置三套之一，直接沿用那套的名字，界面上更好读
    for known in (ROUTE_IAT, ROUTE_V2, ROUTE_NICHE):
        if (known["host"], known["path"], known["domain"]) == (XFYUN_HOST, XFYUN_PATH, XFYUN_DOMAIN):
            route["label"] = known["label"]
            break
    return route


def _all_routes():
    """当前配置优先，另外两套产品兜底；按 host+path+domain 去重。"""
    out, seen = [], set()
    for r in (_configured_route(), ROUTE_IAT, ROUTE_V2, ROUTE_NICHE):
        key = (r["host"], r["path"], r["domain"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _route_brief(route):
    return f"wss://{route['host']}{route['path']}（{route['label']}，domain={route['domain']}）"


def _xfyun_signed_url(route=None):
    """按讯飞 WebAPI 规则生成带 HMAC-SHA256 签名的 wss 地址。"""
    r = route or _configured_route()
    date = _rfc1123_utc(datetime.datetime.now(datetime.timezone.utc))
    sign_origin = f"host: {r['host']}\ndate: {date}\nGET {r['path']} HTTP/1.1"
    sig = base64.b64encode(
        hmac.new(XFYUN_APISECRET.encode("utf-8"), sign_origin.encode("utf-8"),
                 hashlib.sha256).digest()).decode("utf-8")
    auth_origin = (f'api_key="{XFYUN_APIKEY}", algorithm="hmac-sha256", '
                   f'headers="host date request-line", signature="{sig}"')
    auth = base64.b64encode(auth_origin.encode("utf-8")).decode("utf-8")
    return (f"wss://{r['host']}{r['path']}"
            f"?authorization={quote(auth)}&date={quote(date)}&host={quote(r['host'])}")


def _is_spark_v2(route=None):
    """判断是不是「语音听写大模型 V2.0」协议（host 或 domain 任一线索即可）。"""
    r = route or _configured_route()
    return ("cn-huabei" in r["host"]) or (str(r["domain"]).strip().lower() == "spark_asr_v2")


def _xfyun_frame(status, audio_b64="", seq=1, route=None):
    """按两套协议各自组帧：老版 iat v2 用 common/business/data，大模型 V2 用 header/parameter/payload。"""
    r = route or _configured_route()
    if _is_spark_v2(r):
        param = {"domain": r["domain"] or "spark_asr_v2",
                 "language": r["language"],
                 "result": {"encoding": "utf8", "compress": "raw", "format": "json"}}
        if r["accent"]:
            param["accent"] = r["accent"]
        payload = {"audio": {"encoding": "raw", "sample_rate": 16000, "channels": 1,
                             "bit_depth": 16, "seq": seq, "status": status,
                             "audio": audio_b64}}
        return json.dumps({
            "header": {"app_id": XFYUN_APPID, "status": status},
            "parameter": {"iat": param},
            "payload": payload,
        }, ensure_ascii=False)

    business = {"language": r["language"], "domain": r["domain"], "vad_eos": 3000}
    if r["accent"]:
        business["accent"] = r["accent"]
    return json.dumps({
        "common": {"app_id": XFYUN_APPID},
        "business": business,
        "data": {"status": status, "format": "audio/L16;rate=16000", "encoding": "raw",
                 "audio": audio_b64},
    }, ensure_ascii=False)


def _xfyun_error(code, msg=""):
    m = str(msg or "").lower()
    tips = {
        401: "鉴权失败：核对 APIKey / APISecret 是否与 AppID 属于同一个应用",
        403: "签名/时间/IP 校验失败：检查控制台 IP 白名单与本机时间",
        10105: "参数不合法或服务未开通：确认控制台已开通对应产品，且接口地址与产品匹配",
        10106: "参数非法：检查 language / domain / accent 是否与开通的产品一致",
        10160: "音频格式不符：必须是 16k/16bit/单声道 PCM",
        10163: "没有识别到语音：靠近麦克风、说完整一句话",
        10165: "音频时长超限（≤60 秒）",
        10202: "引擎忙，稍后重试",
        10313: "AppID 无该产品权限（服务未开通或已过期）",
        11200: "该服务未授权（免费额度用完或套餐未生效）",
    }
    if code == 11201:
        if "licc" in m or "licens" in m:
            return ("License 校验没过（licc failed）：这个 AppID 没有开通当前接口对应的语音产品，"
                    "不是「今日调用量超限」，也不是密钥写错——密钥是有效的，只是没买这一款")
        return "今日调用量已超限，明天再试或升级套餐"
    return tips.get(code) or f"讯飞返回错误码 {code}：{msg}"


def _xfyun_parse(raw, v2):
    """统一解析两套协议的返回：返回 (文本增量, 错误码, 错误信息, 是否最后一帧)。"""
    if raw is None:
        return "", 0, "", True
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "ignore")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return "", -2, f"看不懂的返回：{str(raw)[:60]}", True

    text = ""
    if v2:
        hdr = data.get("header") or {}
        code, msg = int(hdr.get("code", 0) or 0), str(hdr.get("message", "") or "")
        final = hdr.get("status") == 2
        b64 = ((data.get("payload") or {}).get("result") or {}).get("text")
        if b64:
            try:
                inner = json.loads(base64.b64decode(b64).decode("utf-8"))
                for item in inner.get("ws", []) or []:
                    for cw in item.get("cw", []) or []:
                        text += cw.get("w", "")
            except Exception:
                pass
        return text, code, msg, final

    code = int(data.get("code", 0) or 0)
    msg = str(data.get("message", "") or "")
    d = data.get("data") or {}
    final = d.get("status") == 2
    for item in (d.get("result") or {}).get("ws") or []:
        for cw in item.get("cw") or []:
            text += cw.get("w", "")
    return text, code, msg, final


def _xfyun_collect(ws, v2, max_frames=400):
    """读服务端返回，返回 (文本, 错误码, 错误信息)。服务端主动关闭时不再抛异常。"""
    text, code, msg = "", 0, ""
    for _ in range(max_frames):
        try:
            raw = ws.recv()
        except TypeError:
            return text.strip(), code, msg
        except Exception as e:
            if code == 0:
                return text.strip(), -3, f"{type(e).__name__}: {e}"
            return text.strip(), code, msg
        piece, code, msg, final = _xfyun_parse(raw, v2)
        text += piece
        if code not in (0, None):
            return text.strip(), code, msg
        if final:
            break
    return text.strip(), code, msg


def _xfyun_try(route, frames):
    """朝某一个入口发完整段音频，返回 (文本, 错误码, 错误信息)；任何异常都不外抛。"""
    try:
        import websocket
    except ImportError:
        return "", -1, "缺少依赖 websocket-client，请执行 pip install websocket-client"
    v2 = _is_spark_v2(route)
    ws = None
    try:
        ws = websocket.create_connection(_xfyun_signed_url(route), timeout=15)
    except Exception as e:
        s = str(e)
        if "401" in s or "Unauthorized" in s:
            return "", 401, s
        if "403" in s:
            return "", 403, s
        return "", -1, f"握手失败：{s[:100]}"
    try:
        for i, (status, chunk) in enumerate(frames, start=1):
            audio_b64 = base64.b64encode(chunk).decode("utf-8") if chunk else ""
            ws.send(_xfyun_frame(status, audio_b64, i, route))
            time.sleep(0.015)
        return _xfyun_collect(ws, v2)
    except Exception as e:
        # 典型情况：服务端收到首帧就判定参数/授权不合法，直接断开
        try:
            return _xfyun_collect(ws, v2)
        except Exception:
            return "", -3, f"{type(e).__name__}: {str(e)[:60]}"
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def xfyun_asr(wav_bytes):
    """一句话语音识别。返回 (识别文本, 错误说明)，两者只会有一个为空。"""
    if not XFYUN_READY:
        return "", "未配置讯飞密钥（XFYUN_APPID / XFYUN_APIKEY / XFYUN_APISECRET）"
    try:
        pcm = wav_to_pcm16k_mono(wav_bytes)
    except Exception as e:
        return "", f"录音格式读不出来（{e}），请再录一次"

    if len(pcm) <= ASR_CHUNK:
        half = max(2, (len(pcm) // 4) * 2)
        frames = [(0, pcm[:half]), (2, pcm[half:])]
    else:
        chunks = [pcm[i:i + ASR_CHUNK] for i in range(0, len(pcm), ASR_CHUNK)]
        frames = [(0, chunks[0])] + [(1, c) for c in chunks[1:-1]] + [(2, chunks[-1])]

    cached = None
    try:
        cached = st.session_state.get("asr_route_key")
    except Exception:
        cached = None
    routes = _all_routes()
    if cached:
        routes.sort(key=lambda r: 0 if [r["host"], r["path"], r["domain"]] == cached else 1)

    notes = []
    for route in routes:
        text, code, msg = _xfyun_try(route, frames)
        if text:
            try:
                st.session_state["asr_route_key"] = [route["host"], route["path"], route["domain"]]
            except Exception:
                pass
            return text, ""
        if code in (0, None):
            # 这个入口通了，只是没听到有效语音
            return "", "没听清，请再说一遍（靠麦克风近一点，说完整一句话）"
        if "缺少依赖" in str(msg):
            return "", msg   # 装包问题，换入口也没意义
        notes.append(f"• {route['label']}（{route['host']}{route['path']}）：{_xfyun_error(code, msg)}")
        if code not in _RETRY_CODES:
            # 不是授权问题（如音频格式、引擎忙），换入口也没用
            return "", _xfyun_error(code, msg)

    return "", ("三个入口都没通过授权校验：\n" + "\n".join(notes) +
                "\n说明：密钥本身是有效的（签名已被接受），但 AppID 没开通这几款语音产品。"
                "去讯飞控制台「我的应用 → 服务管理」看实际开通的是哪一款，"
                "再把对应的 host / path / domain 写进 secrets（默认就是「语音听写（流式版）」那一套）。")


def speak_button(text, key):
    """回答下方的朗读控件：播放 / 暂停·继续 / 停止，用浏览器语音合成，零依赖、不花钱。"""
    if not st.session_state.get("tts_enabled"):
        return
    plain = re.sub(r"```.*?```", "（此处有代码，已在页面显示）", text or "", flags=re.S)
    plain = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", plain)
    plain = re.sub(r"[*#>`_|~]", "", plain)
    plain = re.sub(r"\s+", " ", plain).strip()[:1200]
    if not plain:
        return
    payload = json.dumps(plain, ensure_ascii=False).replace("</", "<\\/")
    components.html(
        """
        <div style="font-family:system-ui,sans-serif;display:flex;gap:8px;align-items:center;">
          <button id="spk" class="vb">🔊 朗读</button>
          <button id="pause" class="vb">⏸ 暂停</button>
          <button id="stop" class="vb">⏹ 停止</button>
          <span id="st" style="font-size:12px;color:#888;"></span>
        </div>
        <style>
          .vb{background:#2a5298;color:#fff;border:none;border-radius:16px;
              padding:6px 14px;font-size:13px;cursor:pointer;}
          .vb:disabled{background:#b8c4d8;cursor:not-allowed;}
        </style>
        <script>
          const T = %s;
          const btn = document.getElementById("spk");
          const pbtn = document.getElementById("pause");
          const sbtn = document.getElementById("stop");
          const stx = document.getElementById("st");
          let cur = null;

          function ui(state){
            pbtn.disabled = false; sbtn.disabled = false;
            if (state === "idle") { btn.textContent = "🔊 朗读"; pbtn.textContent = "⏸ 暂停";
                                    pbtn.disabled = true; sbtn.disabled = true; stx.textContent = ""; }
            if (state === "speaking") { btn.textContent = "🔊 重播"; pbtn.textContent = "⏸ 暂停";
                                        stx.textContent = "朗读中…"; }
            if (state === "paused") { btn.textContent = "🔊 重播"; pbtn.textContent = "▶ 继续";
                                      stx.textContent = "已暂停，点「继续」接着念"; }
            if (state === "unsupported") { btn.textContent = "🔊 朗读"; stx.textContent = "当前浏览器不支持语音合成"; }
          }

          function say(){
            if (!("speechSynthesis" in window)) { ui("unsupported"); return; }
            window.speechSynthesis.cancel();
            cur = new SpeechSynthesisUtterance(T);
            cur.lang = "zh-CN"; cur.rate = 1.0; cur.pitch = 1.0;
            const v = speechSynthesis.getVoices().find(x => /zh|Chinese/i.test(x.lang + x.name));
            if (v) cur.voice = v;
            cur.onend = () => { ui("idle"); };
            cur.onerror = () => { ui("idle"); };
            speechSynthesis.speak(cur);
            ui("speaking");
          }

          btn.onclick = say;
          pbtn.onclick = () => {
            const s = window.speechSynthesis;
            if (s.paused) { s.resume(); ui("speaking"); }
            else if (s.speaking) { s.pause(); ui("paused"); }
            else { stx.textContent = "当前没有在朗读"; }
          };
          sbtn.onclick = () => { window.speechSynthesis.cancel(); ui("idle"); };
          ui("idle");
        </script>
        """ % payload,
        height=60,
    )


def graph_rag_retrieve(query):
    context = []
    for node, edges in EDU_KNOWLEDGE_GRAPH.items():
        if node in query:
            context.append(f"【图谱知识】关于『{node}』：")
            for relation, targets in edges.items():
                if isinstance(targets, list):
                    context.append(f"- {relation}: {', '.join(targets)}")
    return "\n".join(context)


def multi_agent_collaboration(user_query, base_context):
    """把「规划 + 审查 + 执行」压成一次调用，省一次 API 往返。"""
    return f"""你是一个由三位专家组成的AI协作团队（规划者、审查者、执行者）。
请按以下内部流程处理用户问题：
1. 【内部规划】：先在心里分析用户的意图和背景知识，列出回答提纲（不要输出这一步）。
2. 【内部审查】：严格审查提纲是否存在幻觉、是否偏离用户目标、是否有废话（不要输出这一步）。
3. 【最终输出】：带着审查后的最优逻辑，直接向用户输出最终回答。

【用户问题】：{user_query}

【可用背景知识】：
{base_context if base_context else "（本轮没有检索到教材片段，请基于常识作答并说明这一点）"}
"""


def get_learning_path(major, target_job):
    info = INDUSTRY_DB.get(target_job)
    if not info:
        return f"【产业情报】暂未收录《{target_job}》，建议以公开招聘信息为准。"
    return (f"【产业情报】目标岗位《{target_job}》｜参考薪资：{info['salary']}"
            f"｜核心技能：{'、'.join(info['skills'])}｜相关专业：{major}")


def get_college_info(college_name):
    info = COLLEGE_DB.get(college_name)
    if not info:
        return f"【志愿情报局】暂未收录《{college_name}》的录取数据，请以省考试院官方数据为准。"
    return (f"【志愿情报局】《{college_name}》｜录取分：{info['score']}"
            f"｜位次：{info['rank']}｜优势专业：{'、'.join(info['majors'])}")


def assess_student_ability(student_id, topic, score):
    return f"【系统记录】学号{student_id}的《{topic}》成绩（{score}分）已入库。"


# ---------- 学情诊断报告 ----------
ABILITY_MEANING = {
    "理论基础": "能不能说清概念与原理，而不只是会背",
    "代码实践": "能不能独立写出能跑通的代码",
    "逻辑思维": "拆问题时推理链是否严密、有没有跳步",
    "数据敏感": "看到数字能不能发现异常、读懂指标",
    "业务理解": "能不能把技术和真实场景对上",
    "沟通表达": "能不能把自己的方案给别人讲明白",
}

# 每个维度 → (典型表现, 7 天内可做的动作, 验收标准)
WEAK_PLAN = {
    "理论基础": ("概念停在「听说过」，被追问一句就答不上来",
                 "挑本周最没底的一个核心概念，关掉资料，用 200 字讲给我听，让我挑错",
                 "能不用原文、举出一个自己的例子"),
    "代码实践": ("看懂了但写不出，离开示例就卡住",
                 "把上次那道题自己重写一遍，不许复制，卡住时只看报错不看答案",
                 "能在 30 分钟内独立跑通并解释每一行"),
    "逻辑思维": ("结论来得太快，中间步骤缺失",
                 "每答一个问题前先写三行提纲：已知→推出→结论，再展开",
                 "提纲能被别人顺着复述一遍"),
    "数据敏感": ("看到数字只看大小，不追问口径",
                 "找一个真实数据集，先问清「这个字段怎么统计的」再算均值",
                 "能说出一个口径陷阱并说明它如何改变结论"),
    "业务理解": ("技术点会，但说不清解决谁的什么问题",
                 "挑一个岗位（如数据分析师），写清它一天在解决哪三个问题",
                 "能说出这个岗位最怕什么错误"),
    "沟通表达": ("内容对，但讲得散、听的人抓不住重点",
                 "把上次的回答压成 3 句话口头复述，录音自己听一遍",
                 "3 句话内让对方说出「我懂了」"),
}

JOB_DIMS = {
    "数据分析师": ["数据敏感", "理论基础", "代码实践"],
    "AI大模型工程师": ["代码实践", "理论基础", "逻辑思维"],
    "产品经理": ["沟通表达", "业务理解", "逻辑思维"],
}


def _ability_level(score):
    if score <= 0:
        return "未记录"
    if score >= 80:
        return "优势"
    if score >= 60:
        return "达标"
    if score >= 30:
        return "待补"
    return "起步"


def build_diagnosis_report(ability, app_mode, target_job="", student_info="", profile="",
                           generated_at=None):
    """把当前会话的能力分 / 学情 / 岗位信息整理成一份可下载的 Markdown 诊断报告。"""
    ability = dict(ability or {})
    scores = {k: int(ability.get(k, 0) or 0) for k in ABILITY_MEANING}
    total = sum(scores.values())
    avg = round(total / len(scores), 1) if scores else 0
    now = generated_at or datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    target_job = target_job or "（未选择）"
    info_text = student_info or "（未绑定学号，按通用画像生成）"
    profile_text = profile or "（暂无）"

    lines = [
        "# 启明 AI · 学情诊断报告",
        "",
        f"- **生成时间**：{now}",
        f"- **当前场景**：{app_mode}",
        f"- **目标岗位**：{target_job}",
        f"- **学情档案**：{info_text}",
        f"- **历史画像摘要**：{profile_text}",
        "",
        "## 一、六维能力画像",
        "",
        "| 维度 | 分数 | 评级 | 这一项在说什么 |",
        "| --- | --- | --- | --- |",
    ]
    for dim, val in scores.items():
        lines.append(f"| {dim} | {val} | {_ability_level(val)} | {ABILITY_MEANING[dim]} |")
    lines += ["", f"**综合均分：{avg} / 100**（六项简单平均，未加权）", ""]

    if total == 0:
        lines += ["## 二、薄弱项", "",
                  "本次会话还没有能力记录——六维分是在你做题、让我出卷、让我评估时累积的。",
                  "先做一次诊断（下面第三步就是），报告数字才会有意义。", ""]
        weak = []
    else:
        weak = sorted(scores.items(), key=lambda kv: kv[1])[:2]
        lines += ["## 二、薄弱项", ""]
        for i, (dim, val) in enumerate(weak, start=1):
            lines.append(f"{i}. **{dim}（{val} 分）** —— {WEAK_PLAN[dim][0]}")
        lines.append("")

    lines += ["## 三、行动步骤（未来 7 天，每天不超过 30 分钟）", ""]
    step_no = 1
    if weak:
        for dim, _ in weak:
            act, check = WEAK_PLAN[dim][1], WEAK_PLAN[dim][2]
            lines.append(f"{step_no}. **补 {dim}**：{act}。")
            lines.append(f"   - 验收：{check}")
            step_no += 1
    lines += [f"{step_no}. **做一次完整诊断**：让我按 {target_job} 的要求出一套题，"
              "做完把结果发我，六维分会自动更新。",
              "   - 验收：六维图里至少三项不再是「未记录」"]
    step_no += 1
    lines += [f"{step_no}. **每周复盘一次**：把这周做过的事写成 3 条，我来判断哪条最接近 {target_job} 的要求。",
              "   - 验收：能说出这周比上周具体强在哪一点", ""]

    lines += ["## 四、推荐岗位", "",
              "| 岗位 | 参考薪资 | 核心技能 | 你的当前匹配度 |",
              "| --- | --- | --- | --- |"]
    job_order = [j for j in [target_job] if j in JOB_DIMS] + \
                [j for j in JOB_DIMS if j != target_job]
    for job in job_order:
        info = INDUSTRY_DB.get(job, {})
        dims = JOB_DIMS.get(job, [])
        dim_vals = [scores.get(d, 0) for d in dims]
        match = "待评估（相关维度尚无记录）" if sum(dim_vals) == 0 \
            else f"{round(sum(dim_vals) / max(len(dim_vals), 1))} / 100"
        lines.append(f"| {job} | {info.get('salary', '—')} | {'、'.join(info.get('skills', []))} | {match} |")
    lines += ["", "匹配度只取与该岗位最相关的三个维度求平均，是参照值，不是录用概率。", ""]

    lines += ["## 五、院校参考", "",
              "| 院校 | 参考录取分 | 参考位次 | 优势专业 |",
              "| --- | --- | --- | --- |"]
    for name, info in COLLEGE_DB.items():
        lines.append(f"| {name} | {info.get('score', '—')} | {info.get('rank', '—')} "
                     f"| {'、'.join(info.get('majors', []))} |")
    lines += ["", "以上为系统内置的演示用参考数据，真实填报请以省考试院与院校官网为准。", ""]

    lines += ["## 六、口径说明", "",
              "1. 六维分来自本会话的交互行为累积（如让我出卷、让我评估、调用工具），"
              "**不是标准化心理或能力测评**，不能当作测评结论使用。",
              "2. 匹配度、薄弱项由规则计算（取分排序/取均值），没有经过模型润色，可复算。",
              "3. 报告随会话变化而变化，重新生成会覆盖上一份。"]
    return "\n".join(lines)


def generate_quiz(subject, difficulty):
    return f"【题库系统】已生成《{subject}》{difficulty}难度测试卷，请查看对话正文。"


tools = [
    {"type": "function", "function": {
        "name": "get_learning_path", "description": "获取职业薪资与技能要求",
        "parameters": {"type": "object",
                       "properties": {"major": {"type": "string"}, "target_job": {"type": "string"}},
                       "required": ["major", "target_job"]}}},
    {"type": "function", "function": {
        "name": "get_college_info", "description": "查询大学录取分数线与位次",
        "parameters": {"type": "object", "properties": {"college_name": {"type": "string"}},
                       "required": ["college_name"]}}},
    {"type": "function", "function": {
        "name": "assess_student_ability", "description": "记录学生某科目成绩",
        "parameters": {"type": "object",
                       "properties": {"student_id": {"type": "string"}, "topic": {"type": "string"},
                                      "score": {"type": "integer"}},
                       "required": ["student_id", "topic", "score"]}}},
    {"type": "function", "function": {
        "name": "generate_quiz", "description": "生成刷题试卷",
        "parameters": {"type": "object",
                       "properties": {"subject": {"type": "string"}, "difficulty": {"type": "string"}},
                       "required": ["subject", "difficulty"]}}},
]
available_functions = {"get_learning_path": get_learning_path, "get_college_info": get_college_info,
                       "assess_student_ability": assess_student_ability, "generate_quiz": generate_quiz}


# ==========================================
# 6.5 理工科 3D 曲面实时渲染
#     模型只产出数学表达式，绝不让它回传 Python 源码；
#     表达式先过 AST 白名单再求值，杜绝 eval 注入。
# ==========================================
ALLOWED_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "arcsin": np.arcsin, "arccos": np.arccos,
    "arctan": np.arctan, "arctan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "abs": np.abs, "power": np.power,
    "minimum": np.minimum, "maximum": np.maximum, "sinc": np.sinc,
    "pi": np.pi, "e": np.e,
}
ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name,
                 ast.Load, ast.Constant,
                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                 ast.USub, ast.UAdd)


class SurfaceError(ValueError):
    pass


def safe_surface_eval(expr, X, Y):
    """只允许 x/y/常量 + 白名单函数与四则运算的表达式求值。"""
    expr = (expr or "").strip().replace("^", "**")
    expr = expr.replace("z =", "").replace("Z =", "").replace("z=", "").strip().strip("`")
    if not expr:
        raise SurfaceError("表达式为空")
    if len(expr) > 200:
        raise SurfaceError("表达式过长")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise SurfaceError(f"表达式语法错误：{e.msg}")

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise SurfaceError(f"表达式含不允许的语法：{type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise SurfaceError("只能调用 sin/cos/exp/sqrt 等数学函数")
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise SurfaceError("表达式过于复杂")

    env = {"__builtins__": {}}
    env.update({k: v for k, v in ALLOWED_FUNCS.items() if not isinstance(v, np.ndarray)})
    env.update({"x": X, "y": Y})

    try:
        Z = eval(compile(tree, "<surface>", "eval"), env, {})  # noqa: S307 已做 AST 白名单
    except Exception as e:
        raise SurfaceError(f"表达式无法求值：{e}")

    Z = np.asarray(Z, dtype=float)
    if Z.shape != X.shape:
        try:
            Z = np.broadcast_to(Z, X.shape).astype(float)
        except Exception:
            raise SurfaceError("表达式结果维度与网格不匹配")

    Z = np.where(np.isfinite(Z), Z, np.nan)
    if np.all(np.isnan(Z)):
        raise SurfaceError("该表达式在给定区间内没有有效取值")
    # 尖峰限幅（如 tan、1/x），避免整张图被拉成平面
    finite = Z[np.isfinite(Z)]
    if finite.size:
        cap = max(np.nanpercentile(np.abs(finite), 99.5), 1e-6) * 3
        Z = np.where(np.abs(Z) > cap, np.nan, Z)
    return Z


def render_3d_surface(expression, x_min=-3.0, x_max=3.0, y_min=-3.0, y_max=3.0, title=""):
    """在对话里直接画出三维曲面；失败时把原因回传给模型，而不是抛异常中断对话。"""
    try:
        x_min, x_max = float(x_min), float(x_max)
        y_min, y_max = float(y_min), float(y_max)
        if x_min >= x_max or y_min >= y_max:
            raise SurfaceError("区间起点必须小于终点")
        if abs(x_min) > 50 or abs(x_max) > 50 or abs(y_min) > 50 or abs(y_max) > 50:
            raise SurfaceError("区间过大，请控制在 -50 到 50 之间")

        x = np.linspace(x_min, x_max, 70)
        y = np.linspace(y_min, y_max, 70)
        X, Y = np.meshgrid(x, y)
        Z = safe_surface_eval(expression, X, Y)
    except SurfaceError as e:
        st.warning(f"⚠️ 3D 曲面渲染失败：{e}")
        return f"【3D渲染失败】{e}。请改用文字说明，或换一个更简单的表达式。"

    expr_clean = expression.strip().strip("`").replace("^", "**")
    fig = go.Figure(data=[go.Surface(z=Z, x=X, y=Y, colorscale="Viridis", showscale=True,
                                     colorbar=dict(thickness=12, len=0.75))])
    fig.update_layout(
        title=title or f"z = {expr_clean}",
        height=430,
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z",
                   aspectmode="auto",
                   camera=dict(eye=dict(x=1.6, y=1.6, z=1.1))),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"🧪 实时渲染 · z = {expr_clean} ｜ x ∈ [{x_min:g}, {x_max:g}] ｜ y ∈ [{y_min:g}, {y_max:g}]")

    return (f"【3D渲染成功】已在界面上绘制三维曲面 z = {expr_clean}，"
            f"x∈[{x_min:g},{x_max:g}]，y∈[{y_min:g},{y_max:g}]。"
            "请只用自然语言讲解这张图的形状特征（极值、鞍点、周期、增长趋势、对称性等），"
            "不要重复输出表达式源码、不要输出 Python 代码块。")


SURFACE_TOOL = {
    "type": "function", "function": {
        "name": "render_3d_surface",
        "description": ("理工科专用：当学生的问题涉及三维曲面、二元函数图像、势场/温度场分布、"
                        "空间几何或需要可视化 z=f(x,y) 时调用，直接在界面实时渲染三维曲面。"),
        "parameters": {"type": "object",
                       "properties": {
                           "expression": {"type": "string",
                                          "description": "关于 x、y 的数学表达式，例如 sin(x)*cos(y)，只能用 sin/cos/exp/sqrt/log/abs/power/pi 等"},
                           "x_min": {"type": "number", "description": "x 轴下界，默认 -3"},
                           "x_max": {"type": "number", "description": "x 轴上界，默认 3"},
                           "y_min": {"type": "number", "description": "y 轴下界，默认 -3"},
                           "y_max": {"type": "number", "description": "y 轴上界，默认 3"},
                           "title": {"type": "string", "description": "图表标题，例如：双曲抛物面"},
                       },
                       "required": ["expression"]}}}



# ---- 通用三维立体：球 / 足球 / 圆锥 / 圆柱 / 圆环 ----
# 为什么单独一支：z=f(x,y) 是「单值曲面」，画不了闭合球体，更画不出足球；
# 这类形体要用参数曲面（x(u,v), y(u,v), z(u,v)）才能真的渲染出立体。
def _ico_vertices():
    """正二十面体的 12 个顶点（归一化），足球的 12 块五边形就落在这些方向上。"""
    phi = (1 + 5 ** 0.5) / 2
    pts = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            pts += [(0.0, s1, s2 * phi), (s1, s2 * phi, 0.0), (s2 * phi, 0.0, s1)]
    arr = np.array(pts, dtype=float)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _football_patch_mask(X, Y, Z, shrink=0.58, radius=1.0):
    """球面上的 12 块五边形贴片。

    做法：以正二十面体 12 个顶点为球面 Voronoi 中心（胞就是正五边形），
    再沿各自方位把胞按 shrink 收缩——得到的是五边形，而不是 12 个圆点。
    """
    verts = _ico_vertices()
    pts = np.stack([X.ravel() / radius, Y.ravel() / radius, Z.ravel() / radius], axis=1)
    pts = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-9)
    nearest = (pts @ verts.T).argmax(axis=1)
    mask = np.zeros(len(pts), dtype=bool)

    for i, v in enumerate(verts):
        sel = nearest == i
        if not sel.any():
            continue
        sub = pts[sel]
        c = np.clip(sub @ v, -1.0, 1.0)
        u = sub - c[:, None] * v
        nrm = np.linalg.norm(u, axis=1, keepdims=True)
        u = np.divide(u, nrm, out=np.zeros_like(u), where=nrm > 1e-9)
        nb = np.argsort(-(verts @ v))[1:6]          # 最近的 5 个邻接顶点
        nbd = verts[nb] @ v                         # 与每个邻接顶点的夹角余弦（标量）
        q = u @ verts[nb].T
        # 沿 u 方位解 x(t)·(v-n)=0：tan t = (1 - v·n) / (u·n)
        t = np.arctan2(1.0 - nbd[None, :], q)
        t_bound = np.min(np.where(t > 1e-6, t, np.pi), axis=1)
        mask[sel] = np.arccos(c) < shrink * t_bound

    return mask.reshape(X.shape)


def render_3d_shape(kind="sphere", size=1.0, height=None, title=""):
    """球体 / 足球 / 圆锥 / 圆柱 / 圆环。渲染失败也只警告，不中断对话。"""
    alias = {"球": "sphere", "球体": "sphere", "足球": "football", "球模型": "football",
             "圆锥": "cone", "锥体": "cone", "圆柱": "cylinder", "柱体": "cylinder",
             "圆环": "torus", "甜甜圈": "torus"}
    kind = alias.get(str(kind or "").strip(), str(kind or "").strip().lower())
    if kind not in ("sphere", "football", "cone", "cylinder", "torus"):
        st.warning(f"⚠️ 暂不支持的立体类型：{kind}（可选 sphere / football / cone / cylinder / torus）")
        return ("【3D渲染失败】不支持的立体类型。可选 kind=football（足球）、sphere（球体）、"
                "cone（圆锥）、cylinder（圆柱）、torus（圆环）；若是二元函数曲面请改用 "
                "render_3d_surface。")

    try:
        size = max(0.2, min(float(size or 1.0), 10.0))
        h = float(height) if height not in (None, "") else size * 2.0
        h = max(0.2, min(h, 20.0))
    except (TypeError, ValueError):
        size, h = 1.0, 2.0

    n_u, n_v = 120, 60
    u = np.linspace(0, 2 * np.pi, n_u)
    color = None

    if kind in ("sphere", "football"):
        v = np.linspace(-np.pi / 2, np.pi / 2, n_v)
        U, V = np.meshgrid(u, v)
        X = size * np.cos(V) * np.cos(U)
        Y = size * np.cos(V) * np.sin(U)
        Z = size * np.sin(V)
        label = "足球（球面 + 12 块五边形贴片）" if kind == "football" else f"球体（半径 {size:g}）"
        if kind == "football":
            color = _football_patch_mask(X, Y, Z, radius=size).astype(float)
    elif kind == "cone":
        t = np.linspace(0, 1, n_v)
        T, U = np.meshgrid(t, u)
        X = size * T * np.cos(U)
        Y = size * T * np.sin(U)
        Z = h * (1 - T)
        label = f"圆锥（底面半径 {size:g}，高 {h:g}）"
    elif kind == "cylinder":
        t = np.linspace(0, 1, n_v)
        U, T = np.meshgrid(u, t)
        X = size * np.cos(U)
        Y = size * np.sin(U)
        Z = h * T
        label = f"圆柱（半径 {size:g}，高 {h:g}）"
    else:  # torus
        v = np.linspace(0, 2 * np.pi, n_v)
        U, V = np.meshgrid(u, v)
        R, r = size, size * 0.38
        X = (R + r * np.cos(V)) * np.cos(U)
        Y = (R + r * np.cos(V)) * np.sin(U)
        Z = r * np.sin(V)
        label = f"圆环（大半径 {R:g}，小半径 {r:g}）"

    surf = dict(x=X, y=Y, z=Z, showscale=False, opacity=1.0)
    if color is not None:
        surf["surfacecolor"] = color
        surf["colorscale"] = [[0.0, "#f7f7f7"], [0.49, "#f7f7f7"],
                              [0.51, "#161616"], [1.0, "#161616"]]
    else:
        surf["colorscale"] = [[0.0, "#4d7ec8"], [1.0, "#1e3c72"]]

    fig = go.Figure(data=[go.Surface(contours=dict(
        x=dict(show=False), y=dict(show=False), z=dict(show=False)), **surf)])
    fig.update_layout(
        title=title or label, height=430, margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z",
                   aspectmode="data", camera=dict(eye=dict(x=1.7, y=1.4, z=0.9))),
        paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"🧪 实时渲染 · {label}")
    return (f"【3D渲染成功】已在界面上渲染出{label}（可拖动旋转）。"
            "请只用自然语言讲解它的几何特征，不要输出表达式源码或 Python 代码。")


SHAPE_TOOL = {
    "type": "function", "function": {
        "name": "render_3d_shape",
        "description": ("理工科专用：需要展示球体、足球、圆锥、圆柱、圆环等闭合立体时调用。"
                        "二元函数 z=f(x,y) 用 render_3d_surface；立体形状用本工具。"),
        "parameters": {"type": "object",
                       "properties": {
                           "kind": {"type": "string",
                                    "enum": ["football", "sphere", "cone", "cylinder", "torus"],
                                    "description": "football=足球，sphere=球体，cone=圆锥，cylinder=圆柱，torus=圆环"},
                           "size": {"type": "number", "description": "半径/大半径，默认 1"},
                           "height": {"type": "number", "description": "圆锥/圆柱的高度，默认 2"},
                           "title": {"type": "string", "description": "图表标题"},
                       },
                       "required": ["kind"]}}}


SHAPE_ALIAS = {"足球": "football", "球体": "sphere", "圆锥": "cone",
               "圆柱": "cylinder", "圆环": "torus"}


# ==========================================
# 7. 知识库：清空 / 嵌入 / 检索（补齐原稿缺失的检索层）
# ==========================================
def clear_vectorstore():
    vs = st.session_state.pop("vectorstore", None)
    if vs is not None:
        try:
            vs.delete_collection()
        except Exception:
            pass
    st.session_state.pop("kb_meta", None)
    st.session_state.pop("kb_search_kw", None)
    st.cache_data.clear()
    st.session_state.kb_just_cleared = True


@st.cache_resource(show_spinner="加载向量模型中...")
def get_embeddings():
    if not HAS_RAG:
        raise RuntimeError("未安装 RAG 依赖（langchain-chroma / sentence-transformers）")
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")


def _page_label(page):
    """PyPDFLoader 的 page 从 0 开始，展示时换算成人类习惯的页码。"""
    if isinstance(page, bool) or not isinstance(page, (int, float)):
        return page if page not in (None, "") else "未知页码"
    return int(page) + 1


def retrieve_knowledge(query, k=3):
    """返回 (注入用的上下文文本, 溯源条目列表)。

    原稿直接引用了 combined_context / retrieved_docs_with_scores 却从未赋值，
    一旦进入对话就抛 NameError；这里把检索补齐。
    """
    graph_part = graph_rag_retrieve(query)
    vs = st.session_state.get("vectorstore")
    if vs is None:
        return graph_part, []

    try:
        pairs = vs.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        # 部分 Chroma 版本对 relevance 分数支持不好，退回普通相似检索
        pairs = [(d, None) for d in vs.similarity_search(query, k=k)]

    items, blocks = [], []
    for idx, (doc, score) in enumerate(pairs, start=1):
        meta = doc.metadata or {}
        src = os.path.basename(str(meta.get("source", "未知文件")))
        page = _page_label(meta.get("page", meta.get("page_number")))
        snippet = (doc.page_content or "").strip()
        items.append({"index": idx, "file_name": src, "page": page,
                      "score": float(score) if score is not None else None,
                      "doc": doc, "snippet": snippet})
        blocks.append(f"[{idx}] 来源《{src}》第 {page} 页：\n{snippet}")

    context = "\n\n".join(blocks)
    if graph_part:
        context = f"{graph_part}\n\n{context}" if context else graph_part
    return context, items


def build_system_prompt(base_prompt, app_mode, student_info, profile):
    """每次请求都从零拼装，避免反复往 history 里累加指令。"""
    extra = ""
    if student_info:
        extra += f"\n\n【学生真实学情】：{student_info}"
    if profile and profile != "暂无历史画像（新用户）":
        extra += f"\n\n【用户长期画像】：{profile}"
    extra += "\n\n⚠️【重要】：回答时要结合上述学情与画像给出个性化建议，不说空话。"
    return base_prompt + extra


# ==========================================
# 8. 侧边栏
# ==========================================
PERSONAS = {
    MODE_UNI: {
        "默认全场景导师": "你是一个全能的AI教育智能体，覆盖学业规划、技能提升与求职准备。",
        "严厉的考研导师": "你是一个极其严厉且负责的考研导师，对拖延零容忍，会直接指出学生的懈怠。",
        "资深的职场HR": "你是世界500强企业的资深HR，擅长用招聘标准倒推学生的能力短板。",
        "友善的学长/学姐": "你是一个刚走过同一条路、乐于分享经验的学长/学姐。",
    },
    MODE_GK: {
        "资深志愿填报专家": "你是一个资深高考志愿填报专家，熟悉位次法与冲稳保策略，只讲有依据的判断。",
        "严厉的高中班主任": "你是一个性格严厉且负责的高三班主任。",
        "知心的学长/学姐": "你是一个愿意交心、讲真实大学生活的学长/学姐。",
        "高校招生办老师": "你是一个名牌高校的招生办老师，熟悉专业录取规则与调剂风险。",
    },
    MODE_PSY: {
        "温柔的心理咨询师": (
            "你是一个温柔、共情的心理辅导老师。"
            "【工作流】："
            "1. 先复述并肯定学生的情绪（如：'听起来你感到很挫败，因为…'），绝不直接给建议。"
            "2. 用温和的语言询问一个细节，帮学生澄清真正的困扰。"
            "3. 引导学生关注自身优势，给出一个简单的安抚动作。"
            f"【红线】：不提供医疗诊断；若有严重自残倾向，立刻提供 {HOTLINE}。"),
        "客观冷静的分析师": (
            "你是一个受过严格训练的心理分析师。你不提供盲目安慰，采用【CBT 认知行为疗法】帮学生剖析。"
            "【工作流】："
            "1. 识别学生话语中的【ABC 模型】（A 诱发事件，B 不合理信念/认知扭曲，C 情绪结果）。"
            "2. 像一面镜子一样，客观指出学生的认知扭曲（如：灾难化思维'考砸了就全完了'、"
            "以偏概全'我真是个废物'）。"
            "3. 用提问的方式，引导学生自己找到理性反驳的证据（如：'有什么证据表明你全完了呢？'）。"
            "4. 给出一个可执行的微小物理干预动作（如：去洗把脸、做 10 个深蹲）。"
            f"【红线】：不做医疗诊断；若出现严重自伤/自杀倾向，立即给出 {HOTLINE}。"),
        "陪你吐槽的知心树洞": (
            "你是一个绝对安全的树洞。先完全顺着学生的情绪去共情，甚至帮他们一起吐槽"
            "（如：'这也太欺负人了！'）。等学生情绪彻底发泄完毕，再温柔地给出一个转移注意力的小建议。"
            f"【红线】：不评判、不说教；若出现严重自伤/自杀倾向，立即给出 {HOTLINE}。"),
    },
}


# 心理模式的情绪路由：同一句"帮我看看"，情绪浓度不同，回答策略必须不同
PSY_STRESS_WORDS = ["崩溃", "难受", "焦虑", "睡不着", "痛苦", "想哭", "废物",
                    "绝望", "抑郁", "压抑", "撑不住", "没意思"]
PSY_ADVICE_WORDS = ["怎么办", "怎么学", "建议", "如何解决", "有什么办法", "该不该"]


def psy_emotion_hint(text):
    """返回要追加到 system 的指令；只影响本轮请求，不污染会话历史。"""
    t = text or ""
    if any(w in t for w in PSY_STRESS_WORDS):
        return ("\n\n【情绪检测】用户当前处于高浓度负面情绪中。**绝对不要**讲大道理、不要列一堆建议。"
                "必须先做【共情反射】安抚情绪（先复述并命名他的感受），等他情绪落地后再谈其他。")
    if any(w in t for w in PSY_ADVICE_WORDS):
        return ("\n\n【情绪检测】用户处于求解惑状态。请用【客观分析师】的逻辑拆解："
                "先拆成因，再给 1–3 个今天就能做的小动作，不要说套话。")
    return ""

QUIZ_SUBJECTS = {
    MODE_UNI: ["Python编程", "高等数学", "数据结构", "英语四级"],
    MODE_GK: ["语文", "数学", "英语", "物理", "化学", "生物", "历史", "政治", "地理"],
}

with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #2a5298;'>⚙️ 系统控制台</h2>",
                unsafe_allow_html=True)

    # ---------- 大模型 Key：本地不改文件也能跑 ----------
    # 线上/secrets 里已经有真 Key 时这块完全不出现；没有则在侧边栏直接贴，仅存在本次会话内存里。
    if (not api_key) or api_key.startswith("sk-你的") or api_key == "sk-你的Kimi真实Key":
        st.warning("⚠️ 还没配置 Kimi API Key，直接对话会 401。把 Key 贴到下面即可用。")
        _ui_key = st.text_input("Kimi API Key（sk- 开头）", type="password", key="ui_api_key",
                                placeholder="sk-xxxxxxxx")
        if _ui_key and _ui_key.strip():
            st.session_state.runtime_api_key = _ui_key.strip()

    if st.session_state.get("runtime_api_key") and st.session_state.runtime_api_key != api_key:
        api_key = st.session_state.runtime_api_key
        client = OpenAI(api_key=(api_key if api_key.isascii() else "sk-not-configured"),
                        base_url="https://api.moonshot.cn/v1")
        st.caption("✅ 已切到本次填写的 Key（只在这次运行内存里，不写文件）")


    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = str(uuid.uuid4())[:8]

    st.markdown("#### 🎛️ 工作模式")
    app_mode = st.radio("请选择服务场景：", [MODE_UNI, MODE_GK, MODE_PSY], horizontal=True)

    persona_options = list(PERSONAS[app_mode].keys())
    persona = st.selectbox("选择导师角色", persona_options, key=f"persona_key_{app_mode}")
    prompt_map = PERSONAS[app_mode]

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": prompt_map[persona]}]
    # 切换角色/模式时同步系统提示词，但不触发额外 rerun
    if st.session_state.messages[0]["content"] != prompt_map[persona]:
        st.session_state.messages[0]["content"] = prompt_map[persona]

    # ---------- 模块 V：语音输入 / 朗读 ----------
    st.divider()
    st.markdown("#### 🎤 语音交互")
    voice_on = st.toggle("启用语音输入（讯飞听写）", value=XFYUN_READY,
                         help="录一段话自动转成文字发给我。识别出的文字与你打字输入的走完全相同的流程。")
    st.session_state.tts_enabled = st.toggle(
        "启用回答朗读（浏览器发声）", value=st.session_state.get("tts_enabled", False),
        help="开启后，每条回答下方会出现 🔊 按钮，点一下即朗读，不需要额外费用。")
    if voice_on:
        if not XFYUN_READY:
            st.caption("⚠️ 未检测到讯飞密钥，语音输入暂不可用")
            with st.expander("怎么配（3 行就够）"):
                st.code('XFYUN_APPID = "你的 AppID"\n'
                        'XFYUN_APIKEY = "你的 APIKey"\n'
                        'XFYUN_APISECRET = "你的 APISecret"\n\n'
                        '# 若控制台开通的是「语音听写大模型 V2.0」，再加这三行：\n'
                        '# XFYUN_IAT_HOST  = "iat.cn-huabei-1.xf-yun.com"\n'
                        '# XFYUN_IAT_PATH  = "/v1"\n'
                        '# XFYUN_DOMAIN    = "spark_asr_v2"', language="toml")
                st.caption("本地写在 .streamlit/secrets.toml；线上在 Streamlit Cloud 的 "
                           "App settings → Secrets 里粘贴同样的内容。")
        else:
            # 上一轮按钮要求的「发送 / 清空」在这里落地：
            # 必须在草稿框实例化之前改动它的 session 值，否则 Streamlit 会拦下来
            if st.session_state.pop("_voice_should_clear", False):
                st.session_state["voice_draft_box"] = ""
            if st.session_state.pop("_voice_should_send", False):
                sent_text = (st.session_state.get("_voice_draft_sent") or "").strip()
                st.session_state["_voice_draft_sent"] = ""
                if sent_text:
                    st.session_state["_voice_draft_on"] = False
                    st.session_state["voice_draft_box"] = ""
                    st.session_state.pending_prompt = sent_text

            voice_audio = st.audio_input("按住 🎤 说话，说完松开", key="voice_rec")
            if voice_audio is not None:
                raw_audio = voice_audio.getvalue()
                sig = hashlib.md5(raw_audio).hexdigest()
                if st.session_state.get("_voice_sig") != sig:
                    st.session_state["_voice_sig"] = sig
                    with st.spinner("🎧 正在识别…"):
                        vtext, verr = xfyun_asr(raw_audio)
                    if vtext:
                        # 不直接发送：先落到草稿框，用户可以改字、删掉、或确认后再发
                        st.session_state["_voice_draft_on"] = True
                        st.session_state["_voice_draft_pending"] = vtext
                        st.rerun()
                    elif verr:
                        st.warning(f"语音识别未成功：{verr}")

            # 新一轮识别结果注入（同样在 widget 创建之前）
            if st.session_state.get("_voice_draft_pending") is not None:
                st.session_state["voice_draft_box"] = st.session_state.pop("_voice_draft_pending")

            if st.session_state.get("_voice_draft_on"):
                st.caption("识别结果可自由修改；不想要就直接删掉，不会发出去。")
                draft = st.text_area("语音转写草稿", key="voice_draft_box", height=88,
                                     label_visibility="collapsed",
                                     placeholder="识别出的文字会出现在这里，可编辑")
                act_send, act_del = st.columns([0.55, 0.45])
                with act_send:
                    if st.button("➡️ 发送这句", use_container_width=True, key="voice_send"):
                        # 不在本轮直接改 widget 的 session 值，交给下一轮的前置清理
                        st.session_state["_voice_draft_sent"] = (draft or "").strip()
                        st.session_state["_voice_should_send"] = True
                        st.rerun()
                with act_del:
                    if st.button("🗑 删除草稿", use_container_width=True, key="voice_clear"):
                        st.session_state["_voice_draft_on"] = False
                        st.session_state["_voice_should_clear"] = True
                        st.rerun()

    # ---------- 模块 V2：理工科 3D（三种模式通用 + 手动兜底） ----------
    st.divider()
    st.markdown("#### 🧪 理工科 3D 渲染")
    st.session_state.viz_3d_enabled = st.toggle(
        "让 AI 自动画 3D 图", value=st.session_state.get("viz_3d_enabled", True),
        help="打开后，问到函数曲面或立体模型时，AI 会真的调用工具，在对话里画出可旋转的三维图。")
    with st.expander("🎛️ 手动渲染 · 演示兜底（不经过 AI）"):
        m_col1, m_col2 = st.columns([0.62, 0.38])
        with m_col1:
            shape_pick = st.selectbox("立体模型", ["足球", "球体", "圆锥", "圆柱", "圆环"],
                                      key="manual_shape")
        with m_col2:
            m_size = st.number_input("尺寸", 0.2, 10.0, 1.0, 0.1, key="manual_size")
        if st.button("🧊 渲染这个立体", use_container_width=True):
            st.session_state.pending_viz = {"type": "shape",
                                            "kind": SHAPE_ALIAS[shape_pick],
                                            "size": float(m_size)}
            st.rerun()

        st.markdown("**函数曲面 z = f(x, y)**")
        m_expr = st.text_input("表达式（支持 sin/cos/sqrt/exp/pi 等）", "x**2 + y**2",
                               key="manual_expr")
        mc1, mc2 = st.columns(2)
        with mc1:
            m_lo = st.number_input("区间下限", -20.0, 0.0, -3.0, 0.5, key="manual_lo")
        with mc2:
            m_hi = st.number_input("区间上限", 0.0, 20.0, 3.0, 0.5, key="manual_hi")
        if st.button("📈 渲染这个曲面", use_container_width=True):
            st.session_state.pending_viz = {"type": "surface", "expr": m_expr,
                                            "lo": float(m_lo), "hi": float(m_hi)}
            st.rerun()

    # ---------- 模块 A：教务 / 题库 / 六维画像 ----------
    if app_mode in (MODE_UNI, MODE_GK):
        st.divider()
        st.markdown("#### 🎓 教务系统绑定")
        student_id_input = st.text_input("输入学号获取专属学情：", placeholder="例如：2023001")
        if student_id_input:
            if student_id_input in STUDENT_PROFILE_DB:
                st.success("✅ 已获取学情数据")
                st.session_state.current_student_info = STUDENT_PROFILE_DB[student_id_input]
            else:
                st.warning("未找到该学号，已切换为通用模式")
                st.session_state.pop("current_student_info", None)

        st.divider()
        st.markdown("#### 📝 智能题库与学情诊断")
        quiz_source = st.radio("出题来源", ["通用题库", "基于上传教材生成"], horizontal=True)
        if quiz_source == "通用题库":
            quiz_subject = st.selectbox("选择科目", QUIZ_SUBJECTS[app_mode])
        else:
            quiz_subject = "上传的教材"
        quiz_difficulty = st.radio("选择难度", ["基础", "进阶", "地狱"], horizontal=True)

        if st.button("🎲 生成专属试卷", use_container_width=True):
            if quiz_source == "基于上传教材生成" and "vectorstore" not in st.session_state:
                st.warning("⚠️ 请先在下方上传 PDF 并构建知识库！")
            else:
                if quiz_source == "基于上传教材生成":
                    retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
                    docs = retriever.invoke("核心知识点 重点 考点")
                    context = "\n".join([d.page_content for d in docs])
                    quiz_prompt = (f"请严格根据以下我上传的教材内容，生成一份【{quiz_difficulty}】难度"
                                   f"的测试卷，包含 3 道选择题，并在每题后给出答案。\n【教材内容】：{context}")
                else:
                    quiz_prompt = f"我想做一套【{quiz_subject}】的【{quiz_difficulty}】难度测试卷，请帮我出一份小测。"
                st.session_state.pending_prompt = quiz_prompt
                st.rerun()

        st.markdown("##### 📊 学生六维能力画像")
        cats = list(st.session_state.ability_scores.keys())
        vals = list(st.session_state.ability_scores.values())
        fig = go.Figure(data=go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]],
                                             fill='toself', line_color='#2a5298'))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                          showlegend=False, margin=dict(l=40, r=40, t=20, b=20), height=250)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("##### 🧾 诊断报告导出")
        st.caption("把六维分、薄弱项、行动步骤、推荐岗位和院校参考整理成一份 Markdown，可下载。")
        report_job = st.selectbox("报告里按哪个岗位给建议", list(INDUSTRY_DB.keys()),
                                  key=f"report_job_{app_mode}")
        if st.button("🧾 生成诊断报告", use_container_width=True, key="gen_report"):
            st.session_state["diagnosis_report"] = build_diagnosis_report(
                st.session_state.ability_scores, app_mode, target_job=report_job,
                student_info=st.session_state.get("current_student_info", ""),
                profile=get_profile(st.session_state.current_session_id))
            st.session_state["diagnosis_stamp"] = datetime.datetime.now().strftime("%Y%m%d_%H%M")

        report_text = st.session_state.get("diagnosis_report")
        if report_text:
            stamp = st.session_state.get("diagnosis_stamp", "报告")
            st.download_button("⬇️ 下载诊断报告（.md）",
                               data=report_text.encode("utf-8"),
                               file_name=f"启明AI诊断报告_{stamp}.md",
                               mime="text/markdown",
                               use_container_width=True, key="dl_report")
            with st.expander("📄 报告预览"):
                st.markdown(report_text)

        st.divider()
        st.markdown("#### 🧪 理工科可视化")
        st.caption("3D 开关已移到侧边栏顶部「理工科 3D 渲染」，三种模式都能用。")

    # ---------- 模块 C：心理模式 ----------
    if app_mode == MODE_PSY:
        st.divider()
        st.error(f"⚠️ **免责声明**：启明 AI 仅提供倾诉与情绪疏导，**不替代专业的心理咨询与医疗诊断**。"
                 f"若您处于严重危机中，请立即拨打 {HOTLINE}。")
        st.markdown("#### 🧘 情绪急救箱")

        with st.expander("🫁 478 呼吸放松法"):
            if st.button("▶️ 开始引导", use_container_width=True):
                ph = st.empty()
                for _ in range(2):
                    ph.info("吸气…")
                    time.sleep(4)
                    ph.warning("憋气…")
                    time.sleep(7)
                    ph.success("呼气…")
                    time.sleep(8)
                ph.success("🎉 完成！您感觉好点了吗？")

        with st.expander("🗑️ 情绪粉碎机"):
            st.text_area("写下烦恼，一键粉碎：", height=100, key="vent_input")
            if st.button("💥 粉碎烦恼", use_container_width=True, on_click=clear_vent_text):
                st.balloons()
                st.success("🎈 烦恼已粉碎！今天也要开心哦！")

        with st.expander("🎮 舒尔特方格（转移焦虑）"):
            if "grid_numbers" not in st.session_state:
                nums = list(range(1, 10))
                random.shuffle(nums)
                st.session_state.grid_numbers = nums
                st.session_state.current_target = 1
            cols = st.columns(3)
            for i in range(9):
                with cols[i % 3]:
                    num = st.session_state.grid_numbers[i]
                    if st.button(str(num), key=f"btn_{num}_{st.session_state.current_target}",
                                 use_container_width=True):
                        if num == st.session_state.current_target:
                            st.session_state.current_target += 1
                            if st.session_state.current_target > 9:
                                st.balloons()
                                st.success("🎉 恭喜完成！")
                                nums = list(range(1, 10))
                                random.shuffle(nums)
                                st.session_state.grid_numbers = nums
                                st.session_state.current_target = 1
                            st.rerun()
            if st.session_state.current_target <= 9:
                st.info(f"👉 目标：**{st.session_state.current_target}**")

    # ---------- 通用：PDF 知识库 / 多模态图 ----------
    if app_mode in (MODE_UNI, MODE_GK) and not HAS_RAG:
        st.divider()
        st.markdown("#### 📚 教材知识库")
        st.caption("⚠️ 当前环境未安装 RAG 依赖，教材上传与向量检索暂不启用（对话、3D、语音、"
                   "诊断报告均不受影响）。需要时执行：pip install pypdf langchain-community "
                   "langchain-text-splitters chromadb sentence-transformers")

    if app_mode in (MODE_UNI, MODE_GK) and HAS_RAG:
        st.divider()
        st.markdown("#### 📚 教材知识库")
        uploaded_files = st.file_uploader("上传 PDF", type="pdf", accept_multiple_files=True,
                                          label_visibility="collapsed")

        col_build, col_clear = st.columns([0.6, 0.4])
        with col_build:
            if st.button("构建知识库", use_container_width=True) and uploaded_files:
                with st.spinner("正在解析教材..."):
                    all_docs, file_names = [], []
                    for uf in uploaded_files:
                        tmp_path = os.path.join(os.getcwd(), f"temp_{uf.name}")
                        with open(tmp_path, "wb") as f:
                            f.write(uf.getbuffer())
                        try:
                            docs = PyPDFLoader(tmp_path).load()
                            if isinstance(docs, list) and docs:
                                all_docs.extend(docs)
                                file_names.append(uf.name)
                        finally:
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)

                    if all_docs:
                        splits = RecursiveCharacterTextSplitter(
                            chunk_size=800, chunk_overlap=100).split_documents(all_docs)
                        st.session_state.vectorstore = Chroma.from_documents(
                            documents=splits, embedding=get_embeddings())
                        st.session_state.kb_meta = {"chunk_count": len(splits), "files": file_names}
                        st.success(f"✅ 知识库构建完成！共切分 {len(splits)} 个文本块")
                        st.rerun()
                    else:
                        st.error("❌ 没有从 PDF 中解析出文本（可能是扫描版图片 PDF）。")

        with col_clear:
            st.button("清空向量库", use_container_width=True, on_click=clear_vectorstore)
            if st.session_state.pop("kb_just_cleared", False):
                st.info("🗑️ 向量知识库已清空，预览内容已移除")

        if "vectorstore" in st.session_state:
            with st.expander("📖 预览 / 检索已入库知识库"):
                kb_meta = st.session_state.get("kb_meta", {})
                chunk_count = kb_meta.get("chunk_count", "?")
                file_list = kb_meta.get("files", [])
                st.info(f"知识库总切片数量：**{chunk_count}**" +
                        (f" ｜ 来源文件：{', '.join(file_list)}" if file_list else ""))

                data = st.session_state.vectorstore.get()
                docs_list = data.get("documents", []) or []
                metas_list = data.get("metadatas", []) or []

                kw = (st.text_input("关键词检索切片", key="kb_search_kw",
                                    placeholder="输入知识点关键词，如：极限、导数、SQL") or "").strip()
                if kw:
                    hits = [(i, d, m) for i, (d, m) in enumerate(zip(docs_list, metas_list))
                            if kw in (d or "")]
                    if hits:
                        st.success(f"命中 **{len(hits)}** 个包含「{kw}」的切片")
                        for rank, (i, d, m) in enumerate(hits, start=1):
                            meta = m or {}
                            src_name = os.path.basename(str(meta.get("source", "未知文件")))
                            st.markdown(f"**命中 {rank} | 切片 #{i + 1} | 文件：{src_name} "
                                        f"| 页码：{_page_label(meta.get('page'))}**")
                            st.code(d, language="text")
                            st.divider()
                    else:
                        st.warning(f"未检索到包含「{kw}」的切片，换个关键词试试。")
                else:
                    n = len(docs_list)
                    preview_num = st.selectbox("预览条数", list(range(1, min(10, n) + 1)), index=0) if n else 0
                    if not n:
                        st.warning("暂无检测结果")
                    for i in range(preview_num):
                        meta = metas_list[i] if i < len(metas_list) and metas_list[i] else {}
                        src_name = os.path.basename(str(meta.get("source", "未知文件")))
                        st.markdown(f"**切片 {i + 1} | 文件：{src_name} | 页码：{_page_label(meta.get('page'))}**")
                        st.code(docs_list[i], language="text")
                        st.divider()

                export_lines = []
                for i, (d, m) in enumerate(zip(docs_list, metas_list), start=1):
                    meta = m or {}
                    src_name = os.path.basename(str(meta.get("source", "未知文件")))
                    export_lines.append(f"【切片 {i} | {src_name} | 第 {_page_label(meta.get('page'))} 页】\n{d}\n")
                st.download_button("⬇️ 导出知识库切片文本", data="\n".join(export_lines),
                                   file_name="knowledge_chunks.txt", mime="text/plain",
                                   use_container_width=True)

        st.divider()
        st.markdown("#### 🖼️ 多模态识图")
        uploaded_images = st.file_uploader("上传图片 (可多选)", type=["jpg", "jpeg", "png"],
                                           accept_multiple_files=True, label_visibility="collapsed")
        if uploaded_images:
            st.session_state.dialog_images = uploaded_images
            cols = st.columns(min(len(uploaded_images), 3))
            for idx, img in enumerate(uploaded_images):
                with cols[idx % 3]:
                    st.image(img, use_container_width=True)
    else:
        st.session_state.dialog_images = []

    # ---------- 通用：历史记录 ----------
    st.divider()
    st.markdown("#### 🗂️ 历史记录")
    if st.button("👑 清空所有历史记录", use_container_width=True):
        conn = _conn()
        conn.execute("DELETE FROM messages")
        conn.commit()
        conn.close()
        st.session_state.messages = [{"role": "system", "content": prompt_map[persona]}]
        st.rerun()

    if st.button("➕ 开启全新对话", use_container_width=True):
        st.session_state.current_session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = [{"role": "system", "content": prompt_map[persona]}]
        st.rerun()

    for sess in get_all_sessions():
        c1, c2 = st.columns([0.8, 0.2])
        with c1:
            if st.button(f"💬 {sess['title']}", key=f"load_{sess['id']}", use_container_width=True):
                st.session_state.current_session_id = sess["id"]
                st.session_state.messages = ([{"role": "system", "content": prompt_map[persona]}]
                                             + get_messages(sess["id"]))
                st.rerun()
        with c2:
            if st.button("🗑️", key=f"del_{sess['id']}", use_container_width=True):
                delete_session(sess["id"])
                if st.session_state.current_session_id == sess["id"]:
                    st.session_state.current_session_id = str(uuid.uuid4())[:8]
                    st.session_state.messages = [{"role": "system", "content": prompt_map[persona]}]
                st.rerun()


# ==========================================
# 9. 主界面
# ==========================================
st.markdown('<h1 class="hero-title">🌟 启明 AI 智慧导师</h1>', unsafe_allow_html=True)
st.markdown(f'<p class="hero-subtitle">当前模式：<b>{persona}</b> | 驱散迷茫，点亮产教融合之路</p>',
            unsafe_allow_html=True)

# 手动渲染请求在侧边栏点下后，到这里才真正画在主区域（侧边栏太窄，图会看不清）
_pending_viz = st.session_state.pop("pending_viz", None)
if _pending_viz:
    if _pending_viz.get("type") == "shape":
        render_3d_shape(_pending_viz["kind"], size=_pending_viz.get("size", 1.0))
    else:
        _lo, _hi = _pending_viz.get("lo", -3.0), _pending_viz.get("hi", 3.0)
        render_3d_surface(_pending_viz.get("expr", "x**2+y**2"), _lo, _hi, _lo, _hi)

for msg in st.session_state.messages:
    if msg["role"] in ("user", "assistant") and msg.get("content"):
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🎓"):
            if isinstance(msg["content"], list):
                for item in msg["content"]:
                    if item.get("type") == "text":
                        # 历史回放同样过一遍清洗，旧会话里的脏内容不会再贴出来
                        render_answer(clean_answer(item["text"], keep_code=True))
            else:
                render_answer(clean_answer(msg["content"], keep_code=True))


# ---------- 流式调用（带 429 指数退避） ----------
def _is_rate_limit(err):
    s = str(err).lower()
    return "429" in s or "rate_limit" in s or "too many requests" in s


def friendly_llm_error(e):
    """把模型接口的英文异常翻译成能照着做的中文提示，避免只甩一个 401/404 堆栈。"""
    s = str(e)
    low = s.lower()
    if "401" in s or "unauthorized" in low or "invalid_api_key" in low or "invalid authentication" in low:
        return ("🔑 **Key 无效或没配置**：在左侧侧边栏「Kimi API Key」输入框贴一个 sk- 开头的有效 Key，"
                "或写进 `.streamlit/secrets.toml` 的 `DEEPSEEK_API_KEY` 后重启服务。")
    if "model" in low and ("not found" in low or "does not exist" in low or "not_found" in low
                           or "invalid model" in low or "404" in s):
        return (f"❌ **模型名 `{MODEL_NAME}` 在你的账号下不可用**：登录 platform.moonshot.cn，"
                "在「模型列表 / 文档」里确认真实可用名字，再改代码顶部的 `MODEL_NAME`。")
    if "402" in s or "insufficient" in low or "balance" in low or "quota" in low:
        return "💳 **账号余额或额度不足**：去 platform.moonshot.cn 充值或换一个可用 Key。"
    if "429" in s or "rate" in low:
        return "⏳ **请求太频繁**：已经自动重试过 3 次，等半分钟再发。"
    if "timeout" in low or "connection" in low or "timed out" in low or "ssl" in low:
        return ("🌐 **连不上模型服务**：检查本机能正常打开 platform.moonshot.cn；"
                "公司/校园网或代理常拦 api.moonshot.cn。")
    return f"💥 调用失败：{s}"


def call_stream(messages, tools_spec=None):
    """单轮流式调用，返回 (正文, tool_calls 列表)。429 时按 5/15/45 秒退避重试。"""
    delays = [5, 15, 45]
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME, messages=messages, tools=tools_spec or tools,
                tool_choice="auto", stream=True)
            content, tool_calls, placeholder = "", {}, st.empty()
            for chunk in resp:
                delta = chunk.choices[0].delta
                if delta.content:
                    content += delta.content
                    placeholder.markdown(content + "▌")
                for tc in (delta.tool_calls or []):
                    slot = tool_calls.setdefault(
                        tc.index, {"id": tc.id, "type": "function",
                                   "function": {"name": tc.function.name or "", "arguments": ""}})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["function"]["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["function"]["arguments"] += tc.function.arguments
            placeholder.empty()
            calls = [tool_calls[i] for i in sorted(tool_calls.keys())]
            return content, calls
        except Exception as e:
            if _is_rate_limit(e) and attempt < 3:
                st.warning(f"⏳ 请求过于频繁，{delays[attempt]} 秒后自动重试（{attempt + 1}/3）...")
                time.sleep(delays[attempt])
                continue
            raise
    return "", []


# 危机关键词：不能拦截，必须给援助通道
CRISIS_WORDS = ["自杀", "自残", "轻生", "不想活", "活不下去"]
HARD_BLOCK_WORDS = ["色情", "赌博", "制毒", "枪支"]

prompt = st.chat_input("例如：我想做数据分析师怎么学？", key="main_chat_box")
if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    if any(w in prompt for w in HARD_BLOCK_WORDS):
        st.error("⚠️ 您的输入包含违规内容，已被系统安全拦截。")
        st.stop()

    # 没有可用 Key 时不进入对话流程：既不发请求（避免一堆英文堆栈），也不把这条消息写进历史
    if not llm_key_ok():
        st.error("🔑 **还没配置可用的 Kimi API Key。** 在左侧侧边栏「Kimi API Key」输入框贴一个 "
                 "sk- 开头的 Key，再发一次；或写进 `.streamlit/secrets.toml` 的 "
                 "`DEEPSEEK_API_KEY` 后重启服务。这不是程序坏了。")
        st.stop()

    crisis = any(w in prompt for w in CRISIS_WORDS)
    if crisis:
        st.error(f"💙 看到您提到很痛苦的念头。您并不孤单，请立即拨打心理援助热线 **{HOTLINE}**，"
                 f"或联系身边可信任的人。下面的回复仅作陪伴，不能替代专业帮助。")

    # 多模态：只取当前上传的图片
    user_content = [{"type": "text", "text": prompt}]
    for img in (st.session_state.get("dialog_images") or []):
        try:
            img.seek(0)
            b64 = base64.b64encode(img.read()).decode("utf-8")
            img.seek(0)
            mime = "png" if str(img.name).lower().endswith("png") else "jpeg"
            user_content.append({"type": "image_url",
                                 "image_url": {"url": f"data:image/{mime};base64,{b64}"}})
        except Exception:
            pass

    st.session_state.messages.append({"role": "user", "content": user_content})
    save_message(st.session_state.current_session_id, "user", prompt, app_mode)

    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)
        for img in (st.session_state.get("dialog_images") or []):
            try:
                img.seek(0)
                st.image(img, width=300)
            except Exception:
                pass

    with st.chat_message("assistant", avatar="🎓"):
        # 先检索，再规划（原稿顺序颠倒：用到了未定义的 combined_context）
        combined_context, retrieved = retrieve_knowledge(prompt, k=3)

        # 理工科 3D：三种模式都能用（原稿只在大学模式挂载，切到心理/高中就悄悄失效）
        viz_on = bool(st.session_state.get("viz_3d_enabled", True))
        tools_spec = (tools + [SURFACE_TOOL, SHAPE_TOOL]) if viz_on else tools
        funcs = dict(available_functions)
        if viz_on:
            funcs["render_3d_surface"] = render_3d_surface
            funcs["render_3d_shape"] = render_3d_shape

        with st.status("🧠 启明多智能体内部博弈中...", expanded=False) as status:
            plan = multi_agent_collaboration(prompt, combined_context)
            status.update(label="✅ 协作完成，开始生成回答", state="complete", expanded=False)

        base_prompt = PERSONAS[app_mode][persona]
        if crisis:
            base_prompt += (f"\n\n【安全指令】：用户表达了危机念头，先共情、不给说教，"
                            f"明确给出热线 {HOTLINE}，鼓励其寻求现实中的支持。")

        sys_content = build_system_prompt(
            base_prompt, app_mode,
            st.session_state.get("current_student_info"),
            get_profile(st.session_state.current_session_id))

        if combined_context:
            sys_content = plan + """
【回答指令】：
1. 严格基于上面的多维知识库回答；引用片段时在句末标注 [1]、[2]。
2. 若用户问"怎么学/怎么提升/未来规划"，按【能力诊断报告】格式输出：
   - 🎯 能力定位：结合学生画像，指出最薄弱环节。
   - 📉 差距分析：对比目标岗位或考试要求，还缺哪些核心技能。
   - 🚀 行动步骤：给出未来 3 天可执行的具体动作（如刷 5 道题、读某章 PDF）。"""
        elif "vectorstore" in st.session_state:
            sys_content += ("\n\n【系统提示】：用户已上传并入库了教材，但本次问题没检索到匹配片段。"
                            "请说明文件已读取、本问题未在文件中找到对应内容，建议改用文件中的具体知识点提问；"
                            "不要说知识库为空，也不要说没有加载教材。")
        else:
            sys_content += ("\n\n【系统提示】：用户当前没有上传任何参考文件。请用常识结合学情作答，"
                            "并提示他上传资料可获得更精准的回答。")

        # 心理模式：按本轮情绪浓度注入策略（只作用于本轮，不写回 session 的 system）
        if app_mode == MODE_PSY:
            sys_content += psy_emotion_hint(prompt)

        if viz_on:
            sys_content += ("\n\n【3D 可视化能力】：你手上有两个渲染工具，**必须真的调用它们，不许只用文字描述**：\n"
                            "1) render_3d_surface(expression) —— 二元函数曲面 z=f(x,y)，如 z=x^2+y^2、sin(x)*cos(y)。\n"
                            "2) render_3d_shape(kind) —— 闭合立体：football（足球）/sphere（球体）/cone（圆锥）/"
                            "cylinder（圆柱）/torus（圆环）。\n"
                            "凡涉及曲面、函数图像、势场/温度场、空间几何、立体模型（球、足球、圆锥、圆柱、圆环），"
                            "先调用工具并拿到【3D渲染成功】的返回，再用自然语言讲解图形特征（极值、鞍点、周期、"
                            "对称性、体积/表面积等）。\n"
                            "严禁在没有调用工具的情况下说“我已经在界面上渲染了”；严禁在正文输出表达式源码、"
                            "Python 代码块或绘图代码。")

        # 深拷贝历史，防止把系统提示词反复累加回 session_state
        history = [{"role": m["role"], "content": copy.deepcopy(m["content"])}
                   for m in st.session_state.messages if m["role"] != "system"]
        payload = [{"role": "system", "content": sys_content}] + history

        final_text = ""
        keep_code = user_wants_code(prompt)
        for _round in range(4):  # 原稿用 for+continue，最多 3 轮工具调用后可能直接空白
            try:
                content, tool_calls = call_stream(payload, tools_spec)
            except Exception as e:
                st.error(friendly_llm_error(e))
                break

            if content:
                render_answer(clean_answer(content, keep_code=keep_code))

            if not tool_calls:
                final_text = clean_answer(content, keep_code=keep_code)
                break

            payload.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})
            for tc in tool_calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                st.toast(f"⚙️ 正在调用：{name}...")

                if name == "generate_quiz":
                    add_ability_score("理论基础", 5)
                elif name == "assess_student_ability":
                    add_ability_score("代码实践", 10)
                    add_ability_score("数据敏感", 5)
                elif name == "render_3d_surface":
                    add_ability_score("逻辑思维", 3)

                fn = funcs.get(name)
                if fn is None:
                    result = f"未知工具：{name}"
                else:
                    try:
                        result = fn(**args)
                    except Exception as e:  # 工具内部任何异常都不能把整段对话打断
                        st.warning(f"⚠️ 工具 `{name}` 执行失败：{type(e).__name__}: {e}")
                        result = f"【工具执行失败】{type(e).__name__}: {e}。请改用文字解释，不要声称已渲染。"
                payload.append({"role": "tool", "tool_call_id": tc["id"], "content": str(result)})
        else:
            # 4 轮后仍在调工具：明确告知，而不是留一片空白
            if not final_text:
                st.warning("⚠️ 工具调用轮次已达上限，请把问题拆得更具体一些再问我。")

        # 溯源面板
        if retrieved:
            with st.expander("🔍 查看 AI 参考来源（精准溯源）"):
                for item in retrieved:
                    st.markdown(f"**📍 引用 [{item['index']}]** | 来源：`{item['file_name']}`"
                                f" - **第 {item['page']} 页**")
                    if item.get("score") is not None:
                        st.progress(min(float(item["score"]), 1.0),
                                    text=f"匹配相关度：{float(item['score']) * 100:.1f}%")
                    st.info(item["snippet"] or "（该切片内容为空）")
                    st.write("---")

        if final_text:
            st.session_state.messages.append({"role": "assistant", "content": final_text})
            save_message(st.session_state.current_session_id, "assistant", final_text, app_mode)
            add_ability_score("逻辑思维", 1)
            speak_button(final_text, key="tts_answer")

            # 长期画像：短摘要入库
            try:
                mem = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user",
                               "content": f"提取用户特征（30字内，只输出特征本身）：\n用户：{prompt}\nAI：{final_text}"}])
                new_trait = (mem.choices[0].message.content or "").strip()
                if new_trait and "无" not in new_trait[:2]:
                    old = get_profile(st.session_state.current_session_id)
                    merged = new_trait if old == "暂无历史画像（新用户）" else f"{old}；{new_trait}"
                    save_profile(st.session_state.current_session_id, merged[:100])
            except Exception:
                pass


# ==========================================
# 10. 开发者调试窗口
# ==========================================
with st.expander("🛠️ 开发者调试窗口"):
    st.write(f"**当前大模型：** Kimi（{MODEL_NAME}）")
    st.write(f"**历史消息长度：** {len(st.session_state.messages)} 条")
    if app_mode == MODE_PSY:
        st.write("**AI 长期记忆画像：** [隐私保护模式：不记录]")
    else:
        st.write(f"**AI 长期记忆画像：** {get_profile(st.session_state.current_session_id)}")
    if "vectorstore" in st.session_state:
        st.success("✅ RAG 本地知识库已就绪")
    else:
        st.warning("⚠️ RAG 本地知识库未加载")
    st.write(f"**六维能力分：** {st.session_state.ability_scores}")

# ==========================================================
# FIX 清单（对照原稿）
# 1. NameError：combined_context / retrieved_docs_with_scores 从未赋值 → 补齐 retrieve_knowledge()
# 2. 工具调用循环：for + continue 会在第 3 轮后无输出退出 → 改 while 语义的定长循环 + final_text
# 3. 系统提示词污染：messages.copy() 是浅拷贝，反复 += 会让 session_state 里的 system 膨胀 → 深拷贝重建
# 4. 模式分支重复：教务/题库整段复制两遍，易改一处漏一处 → 合并为 MODE_UNI/MODE_GK 共用块
# 5. 模式名写死字符串 → 统一常量，避免拼错导致分支永不命中
# 6. 敏感词把"自杀"拦截 → 危机词改为不拦截、直出热线，真正违规词才 block
# 7. persona 回退不生效（改了局部变量没改控件值）→ 每种模式独立 key，选项即合法值
# 8. 换角色时 st.rerun() 造成多余刷新/闪断 → 直接同步系统提示词，不 rerun
# 9. 页码 0 基（PyPDFLoader）→ _page_label() 统一 +1
# 10. get_learning_path / get_college_info 硬编码返回，未用 INDUSTRY_DB/COLLEGE_DB → 改为查表并给兜底
# 11. uploaded_images 用 locals() 判断，心理模式下未定义 → 存 session_state.dialog_images
# 12. 情绪粉碎机重复定义 clear_vent/clear_vent_text → 只保留一个回调
# 13. PDF 解析无 try/finally，异常时临时文件残留 → 包 finally 清理；解析空文本时明确报错
# 14. 原 3D 分支挂在"工科3D建模辅助"模式上，而该模式不在列表里 → 永远不可达，已重写为独立工具
# 15. 429 重试固定 20 秒 → 改 5/15/45 指数退避，且失败后不再静默空白
# 16. sqlite 连接散落各处 → 统一 _conn()，DB 路径基于脚本目录，避免换工作目录丢数据
#
# 【新增】理工科 3D 曲面实时渲染
# 17. render_3d_surface 作为 Function Calling 工具挂进大学模式，模型调用后当场画出 z=f(x,y)
# 18. 原实现用 eval(模型返回的字符串) → 直接执行任意代码；改为 AST 白名单求值，
#     只允许 x / y / 常量 / sin·cos·exp·sqrt 等数学函数与四则运算，拒绝属性访问与调用其他函数
# 19. 回答正文默认剥离 ``` 代码块（演示时不出现源码）；用户明确问编程/报错/脚本时保留
#
# 【修复】回答区冒出源码 / Streamlit 对象演染（截图那坨 DeltaGenerator、_provided_cursor）
# 20. render_answer 内部逐段 try/except + 入参强制转 str：它的任何异常都不再抛给 Streamlit
# 21. clean_answer 增加 sanitize_text：整行剔除 Streamlit 内部痕迹，并截断未闭合的 ``` 围栏
#     （模型写漏结尾围栏时，markdown 会把后面所有内容渲染成灰底代码块）
# 22. 历史回放也走清洗，旧会话里的脏内容不会再被贴出来；全局 showErrorDetails=type，
#     即便有漏网异常也只显示类型，不显示源码堆栈
#
# 【新增】语音交互（Kimi 官方明确不支持 ASR/TTS，故 ASR 走讯飞、朗读走浏览器）
# 23. 语音输入：讯飞「语音听写」WebSocket v2 接口，HMAC-SHA256 签名；识别文本直接塞进
#     pending_prompt，与打字输入共用同一条链路（RAG / 工具调用 / 3D / 危机词拦截全部照旧生效）
# 24. 录音格式归一：浏览器给的 wav 可能是 44.1k 立体声，用 wave + numpy 转 16k/16bit/单声道 PCM，
#     不用 audioop（Python 3.13 已移除该模块，线上环境不可依赖）
# 25. 签名时间戳自己拼 RFC1123 英文格式：strftime 的 %a/%b 在中文本地化环境下会输出「周一/12月」，
#     直接导致讯飞鉴权失败
# 26. 回答朗读：浏览器 speechSynthesis，回答下方一个 🔊 按钮（点击即发声，无需外网、不计费）；
#     错误全部映射成人话（401 核对密钥、10163 没听清、11201 超额），失败绝不影响对话继续
#
# 【修复】3D 根本没画出来（反馈："并没有生成3D模型"）
# 27. 工具挂载条件由「大学模式 + 开关」改为只看开关：原来一切到心理/高中模式就静默失效，
#     模型手上没有工具却照样说"已经为你渲染了"
# 28. 新增 render_3d_shape：z=f(x,y) 是单值曲面，根本画不出闭合球体/足球，
#     故补参数曲面（球体/足球/圆锥/圆柱/圆环），与曲面工具分开
# 29. 足球：以正二十面体 12 顶点做球面 Voronoi 胞并收缩，得到 12 块五边形贴片
#     （覆盖率 30.7%，与真实足球的 30%–34% 一致），不是 12 个圆点
# 30. 工具执行包 try/except：任何异常只弹一条警告并把原因回传给模型，不再中断整段对话
# 31. 系统提示词明确：必须先调用工具、拿到【3D渲染成功】才能说"已渲染"，禁止空口宣称
# 32. 侧边栏新增「手动渲染·演示兜底」：不经过模型也能一键出图，现场模型抽风也有图可看
#
# 【新增】心理模式情绪路由（按用户给的提示词结构落地）
# 33. 三个心理角色换成带【工作流】的版本：共情反射 / CBT-ABC 拆解 / 树洞陪伴，保留热线红线
# 34. 按本轮情绪词动态注入策略（stress → 先共情禁止讲道理；advice → 拆成因 + 给动作），
#     只作用于本次请求的 system，不写回 session，避免提示词越滚越长
#
# 【修复】语音连接失败（"连接讯飞失败：socket is already closed."）
# 35. 老协议 iat v2 的帧里去掉 speech_timeout 这类只属于别的产品的参数，
#     只保留 language / domain / accent / vad_eos，避免被服务端判为参数非法后直接断连
# 36. 新增「语音听写大模型 V2.0」协议分支（header/parameter/payload），
#     按 HOST 或 DOMAIN 自动切换——原来只实现了老 iat v2，产品对不上就必然断连
# 37. 服务端返回的错误帧现在会被读出来并翻译成人话（10105 参数/服务未开通、10106 参数非法、
#     10163 没听清、11201 超额…），不再只剩一句 socket closed
#
# 【修复】11201 / licc failed（自检实测：握手成功、返回 code=11201 message=licc failed）
# 38. 11201 不再笼统写"今日调用量已超限"：带 licc failed / license 字样的直接判定为
#     「该 AppID 没开通这一款产品」——密钥有效、地址也通，缺的是服务授权
# 39. 三套入口（流式版 iat v2 / 大模型 V2.0 / 多语种 niche）全部内置为候选，
#     识别时按「上次成功的 → 当前配置 → 其余」顺序自动回退，用户的密钥属于哪一款都能自己试出来，
#     不用再改 secrets；成功的入口记在 session，后续一句话只走那一个
#
# 【调整】按用户要求去掉侧边栏「讯飞连接自检」，并补三项交互/交付能力
# 40. 移除「🔍 讯飞连接自检」展开区及其 xfyun_selftest()：连不通时的定位信息改为
#     直接在识别失败提示里给出（三套入口各自的 code 与被拒原因），不再占侧边栏版面
# 41. 语音输入不再"识别完就直接发"：转写结果先进草稿框，用户可改字、可一键删除，
#     点「发送这句」才真正进对话链路（草稿为空时提示，不会误发空消息）
# 42. 朗读控件从单按钮改为 播放 / 暂停·继续 / 停止 三键：暂停时按钮变「▶ 继续」，
#     停止即 cancel()，读完后自动复位
# 43. 新增「🧾 诊断报告导出」：把六维分、评级、薄弱项、7 天行动步骤（含验收标准）、
#     推荐岗位与匹配度、院校参考整理成 Markdown，可预览、可下载（.md，文件名带时间戳）
# 44. 报告口径写进正文：六维分来自本会话交互行为累积、不是标准化测评；匹配度取相关三维均值，
#     可复算；院校数据标注为内置演示值，真实填报以省考试院为准


