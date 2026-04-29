# app.py
# 直播创作者增长 Agent：自动生成打榜福利、海报、话术与复盘
# 运行方式：
# 1) pip install streamlit requests python-dotenv
# 2) 新建 .env，填入：
#    LLM_API_KEY=你的Key
#    LLM_BASE_URL=https://api.openai.com/v1
#    LLM_MODEL=gpt-4o-mini
# 3) streamlit run app.py

from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()


# =========================
# 1. 基础配置
# =========================

@dataclass
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.7
    timeout: int = 90


class LLMClient:
    """OpenAI-compatible Chat Completions client.

    适配大多数兼容 /v1/chat/completions 的模型服务。
    只要你的服务支持 OpenAI 风格接口，就可以通过环境变量替换 base_url/model。
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.endpoint = config.base_url.rstrip("/") + "/chat/completions"

    def chat(self, messages: List[Dict[str, str]], temperature: Optional[float] = None) -> str:
        if not self.config.api_key:
            return self._mock_response(messages)

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        try:
            resp = requests.post(
                self.endpoint,
                headers=headers,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                timeout=self.config.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"【模型调用失败】{type(e).__name__}: {e}\n\n你可以检查 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL 是否正确。"

    def _mock_response(self, messages: List[Dict[str, str]]) -> str:
        """无 API Key 时的本地演示输出，方便先跑通界面。"""
        last = messages[-1]["content"][:300]
        return (
            "【演示模式】当前没有检测到 LLM_API_KEY，所以这里返回模板示例。\n\n"
            "你输入的需求片段：\n"
            f"> {last}\n\n"
            "建议配置 .env 后获得完整 AI 生成结果。"
        )


# =========================
# 2. Agent 基类与工具函数
# =========================

class Agent:
    def __init__(self, name: str, role_prompt: str, llm: LLMClient):
        self.name = name
        self.role_prompt = role_prompt
        self.llm = llm

    def run(self, task: str, context: Dict[str, Any], temperature: Optional[float] = None) -> str:
        messages = [
            {
                "role": "system",
                "content": self.role_prompt,
            },
            {
                "role": "user",
                "content": (
                    "以下是直播创作者项目的上下文，请基于上下文完成任务。\n\n"
                    f"【上下文 JSON】\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
                    f"【你的任务】\n{task}"
                ),
            },
        ]
        return self.llm.chat(messages, temperature=temperature)


def safe_join(items: List[str]) -> str:
    return "、".join([x.strip() for x in items if x.strip()])


def build_project_context(form: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "主播昵称": form["creator_name"],
        "账号定位": form["creator_position"],
        "直播平台": form["platform"],
        "粉丝画像": form["audience"],
        "直播目标": form["goal"],
        "直播主题": form["theme"],
        "预算范围": form["budget"],
        "可提供福利": safe_join(form["benefits"]),
        "历史问题": form["pain_points"],
        "历史数据": {
            "平均在线人数": form["avg_online"],
            "平均场观": form["avg_views"],
            "历史最高打榜分": form["best_score"],
            "常见礼物档位": form["gift_levels"],
        },
        "品牌风格": form["style"],
        "禁用词/注意事项": form["risk_notes"],
    }


# =========================
# 3. 多 Agent 角色
# =========================

INSIGHT_PROMPT = """
你是「直播增长洞察 Agent」。你的任务是分析主播定位、粉丝画像、直播目标和历史数据。
请输出：
1. 核心增长痛点
2. 粉丝打榜动机
3. 礼物档位设计机会
4. 本场直播最适合的转化策略
要求：具体、可执行、不要空话。
""".strip()

WELFARE_PROMPT = """
你是「打榜福利策划 Agent」。你擅长设计抖音/直播间打榜福利、抽奖机制、榜单奖励。
请生成一套完整福利方案，必须包含：
1. 低门槛参与福利
2. 中档位转化福利
3. 高档位榜单福利
4. 抽奖机制
5. 榜单冲刺机制
6. 防争议规则说明
要求：奖励要有吸引力，但不能夸张承诺；要适合小主播落地。
""".strip()

POSTER_PROMPT = """
你是「直播海报与视觉文案 Agent」。
请为本场直播生成海报内容，包含：
1. 海报主标题
2. 副标题
3. 福利分区文案
4. 底部提醒文案
5. 视觉风格建议
6. AI 绘图提示词，适合生成竖版 3:4 抖音/小红书海报
要求：文案短、醒目、可直接放到海报上。
""".strip()

SCRIPT_PROMPT = """
你是「直播话术 Agent」。
请生成一套直播间可直接使用的话术脚本，包含：
1. 开场 1 分钟话术
2. 福利介绍话术
3. 引导打榜话术
4. 感谢大哥/粉丝话术
5. 中场互动话术
6. 最后 10 分钟冲刺话术
7. 避免尴尬冷场的备用话题
要求：自然、亲切、不过度乞求，不使用违规诱导表达。
""".strip()

SHORT_VIDEO_PROMPT = """
你是「短视频预热 Agent」。
请为直播生成 3 条预热视频脚本，分别适合：
1. 直播前一天发布
2. 直播当天发布
3. 开播前 1 小时发布
每条包含：标题、画面设计、口播文案、字幕文案、结尾引导。
要求：短、抓人、适合抖音/小红书。
""".strip()

COMPLIANCE_PROMPT = """
你是「平台合规检查 Agent」。
请检查当前直播方案中可能存在的风险，包括：
1. 绝对化承诺
2. 金钱诱导或不当抽奖表达
3. 平台敏感词
4. 粉丝争议点
5. 未说明规则导致的售后争议
然后给出修改建议和更安全的替代表达。
要求：严格、具体、可替换。
""".strip()

RECAP_PROMPT = """
你是「直播复盘 Agent」。
请生成一份直播后复盘模板，包含：
1. 需要记录的数据指标
2. 福利转化分析表
3. 话术有效性评分
4. 粉丝反馈收集问题
5. 下一场直播优化建议
6. 可复制的复盘表格 Markdown
要求：方便主播或运营在直播结束后 10 分钟内填写。
""".strip()

FINAL_PROMPT = """
你是「直播创作者增长总控 Agent」。
请整合其他 Agent 的输出，生成一份最终可执行方案。
输出结构：
# 直播创作者增长 Agent 完整方案
## 一、项目目标
## 二、核心痛点
## 三、本场增长策略
## 四、打榜福利方案
## 五、海报文案
## 六、直播话术
## 七、短视频预热脚本
## 八、合规提醒
## 九、直播后复盘表
## 十、执行清单
要求：条理清晰、可以直接交给主播执行。
""".strip()


class LiveGrowthOrchestrator:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.agents = {
            "洞察": Agent("洞察", INSIGHT_PROMPT, llm),
            "福利": Agent("福利", WELFARE_PROMPT, llm),
            "海报": Agent("海报", POSTER_PROMPT, llm),
            "话术": Agent("话术", SCRIPT_PROMPT, llm),
            "预热": Agent("预热", SHORT_VIDEO_PROMPT, llm),
            "合规": Agent("合规", COMPLIANCE_PROMPT, llm),
            "复盘": Agent("复盘", RECAP_PROMPT, llm),
            "总控": Agent("总控", FINAL_PROMPT, llm),
        }

    def run_all(self, context: Dict[str, Any]) -> Dict[str, str]:
        outputs: Dict[str, str] = {}

        outputs["1. 增长洞察"] = self.agents["洞察"].run(
            "分析该主播本场直播的增长机会。", context, temperature=0.5
        )

        context_with_insight = {**context, "增长洞察": outputs["1. 增长洞察"]}

        outputs["2. 打榜福利方案"] = self.agents["福利"].run(
            "设计完整打榜福利和抽奖机制。", context_with_insight, temperature=0.75
        )

        context_with_welfare = {**context_with_insight, "打榜福利方案": outputs["2. 打榜福利方案"]}

        outputs["3. 海报文案与绘图提示词"] = self.agents["海报"].run(
            "生成直播打榜海报文案和 AI 绘图提示词。", context_with_welfare, temperature=0.8
        )

        outputs["4. 直播间话术"] = self.agents["话术"].run(
            "生成直播间完整话术脚本。", context_with_welfare, temperature=0.75
        )

        outputs["5. 短视频预热脚本"] = self.agents["预热"].run(
            "生成直播预热视频脚本。", context_with_welfare, temperature=0.8
        )

        context_before_compliance = {
            **context_with_welfare,
            "海报文案与绘图提示词": outputs["3. 海报文案与绘图提示词"],
            "直播间话术": outputs["4. 直播间话术"],
            "短视频预热脚本": outputs["5. 短视频预热脚本"],
        }

        outputs["6. 合规检查"] = self.agents["合规"].run(
            "检查以上方案风险，并给出安全替代表达。", context_before_compliance, temperature=0.3
        )

        outputs["7. 直播后复盘模板"] = self.agents["复盘"].run(
            "生成直播后复盘模板。", context_before_compliance, temperature=0.5
        )

        final_context = {**context_before_compliance, **outputs}
        outputs["8. 最终整合方案"] = self.agents["总控"].run(
            "整合所有结果，输出最终可执行版本。", final_context, temperature=0.45
        )

        return outputs


# =========================
# 4. Streamlit UI
# =========================

st.set_page_config(
    page_title="直播创作者增长 Agent",
    page_icon="🎤",
    layout="wide",
)

st.title("🎤 直播创作者增长 Agent")
st.caption("自动生成：打榜福利 · 海报文案 · 直播话术 · 预热视频 · 合规检查 · 复盘模板")

with st.sidebar:
    st.header("模型配置")
    base_url = st.text_input(
        "LLM_BASE_URL",
        value=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        help="填写兼容 OpenAI Chat Completions 的 base_url",
    )
    model = st.text_input(
        "LLM_MODEL",
        value=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    )
    api_key = st.text_input(
        "LLM_API_KEY",
        value=os.getenv("LLM_API_KEY", ""),
        type="password",
    )
    temperature = st.slider("创意度 temperature", 0.0, 1.2, 0.7, 0.1)

    st.divider()
    st.markdown("**说明**")
    st.write("不填 API Key 也能打开界面，但只会返回演示模板。")


with st.form("growth_form"):
    st.subheader("一、主播与直播信息")
    col1, col2 = st.columns(2)
    with col1:
        creator_name = st.text_input("主播昵称", value="柚柚")
        platform = st.selectbox("直播平台", ["抖音", "小红书", "快手", "视频号", "B站", "其他"])
        creator_position = st.text_area(
            "账号定位",
            value="甜美舞蹈主播，主打陪伴感、舞蹈互动、粉丝福利。",
            height=90,
        )
        theme = st.text_input("本场直播主题", value="520宠粉打榜福利夜")
    with col2:
        audience = st.text_area(
            "粉丝画像",
            value="18-35岁为主，喜欢舞蹈、陪伴、互动感，愿意参与小额打榜和抽奖。",
            height=90,
        )
        goal = st.text_area(
            "直播目标",
            value="提升打榜参与人数，提高中高档礼物转化，增加粉丝粘性。",
            height=90,
        )
        style = st.text_input("品牌/视觉风格", value="甜美、少女感、粉色系、清爽高级")
        budget = st.text_input("福利预算范围", value="200-500元")

    st.subheader("二、福利与历史数据")
    benefits = st.multiselect(
        "可提供福利",
        [
            "举牌",
            "随机舞蹈视频",
            "定制短舞蹈视频",
            "专属长舞蹈",
            "晚安语录",
            "回关",
            "小卡",
            "钥匙扣",
            "周边礼盒",
            "保证书饭撒",
            "语音祝福",
            "粉丝专属称号",
        ],
        default=["举牌", "随机舞蹈视频", "定制短舞蹈视频", "晚安语录", "回关", "小卡", "钥匙扣", "周边礼盒"],
    )

    col3, col4, col5 = st.columns(3)
    with col3:
        avg_online = st.text_input("平均在线人数", value="50-100")
    with col4:
        avg_views = st.text_input("平均场观", value="3000-8000")
    with col5:
        best_score = st.text_input("历史最高打榜分", value="10000+")

    gift_levels = st.text_input("常见礼物档位", value="99分、520分、888分、1000票、5000票、10000分")
    pain_points = st.text_area(
        "历史问题/痛点",
        value="福利介绍不够清晰，海报制作慢，直播中后段容易冷场，复盘不系统。",
        height=90,
    )
    risk_notes = st.text_area(
        "禁用词/注意事项",
        value="避免百分百中奖、保底收益、强诱导充值等表达；抽奖规则要写清楚。",
        height=90,
    )

    submitted = st.form_submit_button("🚀 生成完整增长方案", use_container_width=True)


if submitted:
    form_data = {
        "creator_name": creator_name,
        "platform": platform,
        "creator_position": creator_position,
        "theme": theme,
        "audience": audience,
        "goal": goal,
        "style": style,
        "budget": budget,
        "benefits": benefits,
        "avg_online": avg_online,
        "avg_views": avg_views,
        "best_score": best_score,
        "gift_levels": gift_levels,
        "pain_points": pain_points,
        "risk_notes": risk_notes,
    }

    config = LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
    )
    llm = LLMClient(config)
    orchestrator = LiveGrowthOrchestrator(llm)
    context = build_project_context(form_data)

    progress = st.progress(0)
    status = st.empty()

    # 为了显示进度，这里把 orchestrator 的逻辑拆成逐步执行
    outputs: Dict[str, str] = {}

    agents = orchestrator.agents

    steps = [
        "增长洞察",
        "打榜福利方案",
        "海报文案与绘图提示词",
        "直播间话术",
        "短视频预热脚本",
        "合规检查",
        "直播后复盘模板",
        "最终整合方案",
    ]

    status.info("正在生成增长洞察...")
    outputs["1. 增长洞察"] = agents["洞察"].run("分析该主播本场直播的增长机会。", context, 0.5)
    progress.progress(12)

    context_with_insight = {**context, "增长洞察": outputs["1. 增长洞察"]}

    status.info("正在设计打榜福利方案...")
    outputs["2. 打榜福利方案"] = agents["福利"].run("设计完整打榜福利和抽奖机制。", context_with_insight, 0.75)
    progress.progress(25)

    context_with_welfare = {**context_with_insight, "打榜福利方案": outputs["2. 打榜福利方案"]}

    status.info("正在生成海报文案与绘图提示词...")
    outputs["3. 海报文案与绘图提示词"] = agents["海报"].run("生成直播打榜海报文案和 AI 绘图提示词。", context_with_welfare, 0.8)
    progress.progress(38)

    status.info("正在生成直播间话术...")
    outputs["4. 直播间话术"] = agents["话术"].run("生成直播间完整话术脚本。", context_with_welfare, 0.75)
    progress.progress(50)

    status.info("正在生成短视频预热脚本...")
    outputs["5. 短视频预热脚本"] = agents["预热"].run("生成直播预热视频脚本。", context_with_welfare, 0.8)
    progress.progress(63)

    context_before_compliance = {
        **context_with_welfare,
        "海报文案与绘图提示词": outputs["3. 海报文案与绘图提示词"],
        "直播间话术": outputs["4. 直播间话术"],
        "短视频预热脚本": outputs["5. 短视频预热脚本"],
    }

    status.info("正在做合规检查...")
    outputs["6. 合规检查"] = agents["合规"].run("检查以上方案风险，并给出安全替代表达。", context_before_compliance, 0.3)
    progress.progress(75)

    status.info("正在生成直播后复盘模板...")
    outputs["7. 直播后复盘模板"] = agents["复盘"].run("生成直播后复盘模板。", context_before_compliance, 0.5)
    progress.progress(88)

    status.info("正在整合最终方案...")
    final_context = {**context_before_compliance, **outputs}
    outputs["8. 最终整合方案"] = agents["总控"].run("整合所有结果，输出最终可执行版本。", final_context, 0.45)
    progress.progress(100)
    status.success("生成完成")

    st.divider()
    st.header("✅ 生成结果")

    tab_names = list(outputs.keys())
    tabs = st.tabs(tab_names)
    for tab, name in zip(tabs, tab_names):
        with tab:
            st.markdown(outputs[name])

    export_md = "\n\n".join([f"# {k}\n\n{v}" for k, v in outputs.items()])
    filename = f"直播创作者增长方案_{int(time.time())}.md"

    st.download_button(
        "📥 下载 Markdown 方案",
        data=export_md.encode("utf-8"),
        file_name=filename,
        mime="text/markdown",
        use_container_width=True,
    )


# =========================
# 5. 可选：命令行快速测试
# =========================

if __name__ == "__main__":
    # Streamlit 会执行整个脚本，这里无需额外命令行逻辑。
    pass
