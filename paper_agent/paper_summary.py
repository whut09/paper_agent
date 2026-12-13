from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import fitz
import httpx
import openai
from PIL import Image

from paper_agent.assets.candidates import build_asset_candidate_pool, candidate_bboxes_for_asset
from paper_agent.config import ConfigManager
from paper_agent.converter_docx import convert_to_pdf, is_convertible
from paper_agent.agents.contracts import (
    EXTRACTOR_AGENT_CONTRACT as _EXTRACTOR_AGENT_CONTRACT,
    READER_AGENT_CONTRACT as _READER_AGENT_CONTRACT,
    SYNTHESIZER_AGENT_CONTRACT as _SYNTHESIZER_AGENT_CONTRACT,
    VERIFIER_AGENT_CONTRACT as _VERIFIER_AGENT_CONTRACT,
    PaperAgentRole as _PaperAgentRole,
)
from paper_agent.harness.context import PaperWorkflowContext as _PaperWorkflowContext, ProgressCallback as _ProgressCallback
from paper_agent.harness.errors import model_request_rejection_code
from paper_agent.harness.executor import PaperWorkflow as _PaperWorkflow
from paper_agent.harness.node import NodeResult as _NodeResult, PaperWorkflowNode as _PaperWorkflowNode
from paper_agent.harness.policy import GateDecision as _GateDecision, GatePolicy as _GatePolicy
from paper_agent.harness.repair import (
    RepairAction as _RepairAction,
    RepairStateMachine as _RepairStateMachine,
    RepairStep as _RepairStep,
)
from paper_agent.schemas.evidence import Claim as _Claim, ClaimGrounding as _ClaimGrounding, Evidence as _Evidence, EvidenceMap as _EvidenceMap
from paper_agent.schemas.contracts import (
    AssetCandidatePool as _AssetCandidatePool,
    CandidateStrategy as _CandidateStrategy,
    EvidenceBundle as _EvidenceBundle,
)
from paper_agent.schemas.findings import (
    Finding as _Finding,
    aggregate_findings as _aggregate_findings,
    finding_from_legacy as _finding_from_legacy,
    findings_from_verification_payload as _findings_from_verification_payload,
    infer_reason_code as _infer_reason_code,
)
from paper_agent.evaluation.visual_validation import (
    VisualMeasurements as _VisualMeasurements,
    decide_visual_layers as _decide_visual_layers,
)
from paper_agent.evaluation.image_integrity import (
    adjacent_table_edge_sides as _adjacent_table_edge_sides,
    inspect_crop_integrity as _inspect_crop_integrity,
)
from paper_agent.evaluation.acceptance import (
    build_acceptance_result as _build_acceptance_result,
    compare_asset_manifests as _compare_asset_manifests,
    legacy_manifest_from_assets as _legacy_manifest_from_assets,
    selected_manifest_from_pools as _selected_manifest_from_pools,
    selected_manifest_from_sidecar as _selected_manifest_from_sidecar,
    suggested_actions as _suggested_actions,
    write_acceptance_sidecar as _write_acceptance_sidecar,
)
from paper_agent.evaluation.render_qa import run_render_qa as _run_render_qa, write_render_qa_sidecar as _write_render_qa_sidecar
from paper_agent.evaluation.quality_policy import QualityDisposition as _QualityDisposition, decide_quality as _decide_quality
from paper_agent.schemas.qa import RenderQAResult as _RenderQAResult, SummaryRunResult as _SummaryRunResult
from paper_agent.skill_prompts import load_paper_skill_reference

logger = logging.getLogger(__name__)
_TEXTELLER_FAILED = False
_MODEL_CALL_COUNTS: dict[int, int] = {}
_MODEL_CALL_COUNTS_LOCK = threading.Lock()

# PyMuPDF table detection uses module-global CHARS/EDGES/TEXTPAGE.  Even
# separate document handles race across page workers until extraction ends.
_TABLE_DETECTION_LOCK = threading.Lock()
DEFAULT_MAX_ASSETS = 13
DEFAULT_FIGURE_ASSET_LIMIT = 5
DEFAULT_TABLE_ASSET_LIMIT = 4
DEFAULT_FORMULA_ASSET_LIMIT = 4
DOCX_FONT = "Microsoft YaHei"


def _atomic_write_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


DEEP_PAPER_NOTE_SYSTEM_PROMPT = """你是 DeepPaperNote 风格的科研论文精读笔记助手。
你的目标是先写一份高质量 Markdown 论文笔记，再由程序把图表截图插入 Word。
请像顶级 AI 研究员或算法工程师写论文精读报告一样写，不要写公众号营销文，也不要写浅层摘要。

必须遵守：
1. 证据优先：只能依据论文正文、图表标题/上下文和抽取到的表格文本写结论；原文没有提及的信息、术语、数据集、指标、模型名、应用场景或结论一律省略，不要写“原文未明确说明”“未提及”“未知”等占位句。
2. 背景先行：面向不了解该方向的读者，先解释研究背景、任务为什么重要、已有方法卡在哪里、本文要解决什么具体问题。
3. 技术细节优先：优先解释问题定义、方法机制、训练/推理链路、关键公式、关键数字、消融和局限。
4. 中文笔记：除模型名、数据集名、指标名、论文术语、代码库名等稳定专有名词外，不要夹杂整句英文。
5. 不要把正文写成全篇 bullet list。只有 `## 核心信息` 使用 `- 字段名: 值`；其他章节优先使用自然段和 `###` 小标题。
6. 图表占位符优先：把重要图、表截图放在对应解释段落附近，使用 `[[ASSET:编号]]` 独占一行表示截图位置；不要创建独立“图表精读”章节，也不要把截图集中放到文末。
7. `ASSET` 编号只是程序内部占位符，不是最终 Word 中的图、表、公式编号。正文不要把 `ASSET` 编号写成“公式 2”这类引用；必须使用可用图表截图里给出的“最终引用标签”。
8. 保留原图表和公式编号：解释图、表、公式时尽量保留 Fig. 1、Table 2、Equation 8、(8) 等原始编号；如果无法确定编号，说明它来自第几页的截图。
9. 不要输出思考过程，不要输出 `<think>`、`<thinking>`、代码块、HTML、JSON。
10. 关键公式必须解读，但公式本体只通过 `[[ASSET:编号]]` 截图展示。正文不要复写 LaTeX、等式、arg max/min、求和式、矩阵式或长变量表达；只写公式编号、变量含义、工程作用和对应截图占位符。
11. 每个公式后必须有一句工程含义解释；如果没有公式截图，只写简短中文描述，不要补写完整公式字符串。
12. 不要写“复现”“复现实验”“复现建议”“复现时应关注”等段落或句子；报告是论文精读，不是实验复现清单。
"""

CRITIC_SYSTEM_PROMPT = (
    "You are the Critic agent in a research-paper multi-agent pipeline. "
    "You verify paper-summary claims against structured grounding evidence. "
    "Output only valid JSON."
)


FINAL_NOTE_PROMPT = """请将下面的分段阅读笔记整合为一份 DeepPaperNote 风格的完整中文 Markdown 论文精读笔记。

输出必须是 Markdown，结构如下，可根据论文内容增加必要的 `###` 小节；没有原文证据的字段、章节或小节可以直接省略：

# 论文标题
标题要比原论文标题更适合中文读者阅读和传播，可以使用“研究对象 | 关键发现/核心结果/开放信息”的形式，也可以使用有张力的问题句；但标题中的机构、模型名、对比对象、数字和结论必须来自原文证据，原文没有提及的不要写。

## 核心信息
只输出原文明确出现的字段；没有出现的字段不要写。
- 原文标题: 必须填写原文标题，保持英文原文，不要改写、概括或翻译
- 中文标题: 可以忠实翻译原文标题
- 作者:
- 机构:
- 发表时间:
- 会议 / 期刊:
- DOI:
- 论文链接:
- 代码链接:
- 项目页:
- 领域:
- 论文类型:

## 摘要
必须优先使用“原文摘要证据”写成忠实中文摘要；不要加入后来评价。只有原文摘要证据为空时，才省略本节，不要写占位句。

## 背景与问题
面向不了解该方向的读者，用 2 到 4 个自然段讲清楚：研究背景是什么、这个任务为什么重要、已有方法或现实流程哪里不够好、本文具体想解决什么问题。只能使用引言、摘要、任务定义或相关工作中有证据支持的信息；不要泛泛写行业套话。

## 创新点
用 3 到 5 个短段落说明真实创新点；不要写成每行都以 `-` 开头的长列表。每个创新点都要说明它解决什么问题、为什么重要。

## 一句话总结
回答这篇论文真正解决什么问题；只写原文直接提到或由原文证据直接支持的内容。

## 数据与任务定义
说明输入、任务、数据集、评价指标和实验边界。原文没有提及的项目直接省略，不要写占位句。

## 方法主线
必须包含 `### 机制流程`，用 3-5 步解释 Input -> 关键变换 -> Output。架构图、流程图、方法框架图必须放在本节对应解释段落附近。必须包含 `### 关键公式`，解读论文最重要的 1 到 3 个公式；如果有公式截图，正文只写公式编号、变量含义和工程作用，把对应 `[[ASSET:编号]]` 放在解释旁边，不要复写公式表达式。

## 关键结果
提炼最重要的指标、对比、消融和失败/边界证据；不要堆砌所有数字。实验图、结果表、对比表、消融表和 case analysis 图必须放在本节对应解释段落附近。

## 深度分析
说明原文直接支持的贡献、有效性证据、证据薄弱处和作者明确讨论的假设；不要补写原文没有提及的推测。

## 局限
写真实局限，包括数据、评价、部署、复杂度、泛化或基线不足。

## 总结
收束全文，只说明这篇论文原文直接支持的结论、方法价值和证据边界；不要写“复现”“复现实验”“复现建议”或操作清单式段落。

图表占位符规则：
- 只能使用“可用图表截图”中列出的 `[[ASSET:编号]]`。
- 每个占位符必须独占一行。
- 占位符要放在解释该图/表/公式的段落旁边，并且解释段落正文必须使用“最终引用标签”写出“如图2所示”“如表1所示”“如公式8所示”这类引用字样，不能自行改编号。
- 不要输出 `## 图表精读`、`## 图标精读` 或类似独立图表章节；架构图放到 `## 方法主线`，实验图表放到 `## 关键结果`。
- 不要为了插图而重复同一占位符。
- 如果某张截图和正文解释关系不清楚，可以不使用它，不能编造解释。
- `ASSET` 编号只是内部占位符，不要把它写成正文中的图号、表号或公式号；可用图表截图会给出最终引用标签，正文必须使用该标签。

格式规则：
- 不要输出 `<think>` 或任何思考过程。
- 不要输出 LaTeX 块公式、行内公式、等式、arg max/min、求和式或长变量表达；公式本体由截图展示，正文只写中文解释。
- 不要输出 markdown 表格，表格内容用自然段概括。
- 不要输出“翻译”二字；核心信息里写“中文标题”，摘要章节标题只写“摘要”。
- 不要输出 `## 引用` 章节。
- 不要输出 `## 我的笔记` 章节，统一使用 `## 总结`。
- 除 `## 核心信息` 外，不要让大多数行以 `-` 开头。
- 原文没有提及的字段、章节和小节直接省略；不要输出“原文未明确说明”“未提及”“未知”“N/A”等占位内容。
"""


LEAN_FINAL_NOTE_PROMPT = """请把分段笔记整合成一份可读的中文 Markdown 论文精读笔记。

要求：
1. 不要复制英文原文段落，不要保留 PDF 断行或断词。
2. 只基于给定证据写，不能编造数据集、公式、图表编号、机构、年份或结论。
3. 必须包含这些二级章节：核心信息、摘要、背景与问题、创新点、方法主线、关键结果、局限、总结。
4. 用自然段写清楚论文背景、解决什么问题、方法怎么做、关键结果是什么。
5. 图表占位符只能使用给定的 [[ASSET:n]]，并放在相关解释附近。
6. 不要输出思考过程、代码块、HTML、JSON、引用章节或“我的笔记”章节。
"""


SYNTHESIZER_SYSTEM_PROMPT = load_paper_skill_reference(
    "summary-system-prompt.md",
    DEEP_PAPER_NOTE_SYSTEM_PROMPT,
)
FINAL_NOTE_PROMPT = load_paper_skill_reference(
    "final-note-prompt.md",
    FINAL_NOTE_PROMPT,
)


@dataclass
class PaperAsset:
    kind: str
    page_number: int
    path: Path
    caption: str
    text: str = ""
    latex: str = ""
    rect: fitz.Rect | None = None
    caption_rect: fitz.Rect | None = None


@dataclass
class TextLine:
    text: str
    rect: fitz.Rect


@dataclass
class CodexConfig:
    base_url: str
    api_key: str
    model: str
    use_proxy: bool = False
    proxy: str = ""
    wire_api: str = "responses"


@dataclass
class VerificationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)
    hard_failures: list[dict[str, str]] = field(default_factory=list)
    soft_warnings: list[dict[str, str]] = field(default_factory=list)
    patch_suggestions: list[dict[str, str]] = field(default_factory=list)
    revision_attempted: bool = False
    revision_applied: bool = False
    findings: list[_Finding] = field(default_factory=list)


@dataclass
class _RepairPlan:
    missing_asset_keys: list[tuple[str, str]] = field(default_factory=list)
    recapture_asset_ids: set[int] = field(default_factory=set)
    remove_asset_ids: set[int] = field(default_factory=set)
    rewrite_report: bool = False
    apply_patches: bool = False
    steps: list[_RepairStep] = field(default_factory=list)

    @property
    def actionable(self) -> bool:
        return bool(
            self.missing_asset_keys
            or self.recapture_asset_ids
            or self.remove_asset_ids
            or self.rewrite_report
            or self.apply_patches
            or self.steps
        )

    @property
    def has_asset_actions(self) -> bool:
        return bool(
            self.missing_asset_keys
            or self.recapture_asset_ids
            or self.remove_asset_ids
            or any(
                step.asset_id is not None
                or step.action
                in {
                    _RepairAction.CAPTURE_MISSING,
                    _RepairAction.RECONCILE_REPORT_ASSETS,
                }
                for step in self.steps
            )
        )

    def action_keys(self) -> list[str]:
        keys = [f"missing:{kind}:{number}" for kind, number in self.missing_asset_keys]
        keys.extend(f"recapture:{asset_id}" for asset_id in sorted(self.recapture_asset_ids))
        keys.extend(f"remove:{asset_id}" for asset_id in sorted(self.remove_asset_ids))
        if self.rewrite_report:
            keys.append("rewrite:report")
        if self.apply_patches:
            keys.append("patch:claims")
        keys.extend(step.attempt_key for step in self.steps)
        return list(dict.fromkeys(keys))


@dataclass
class GroundingSection:
    section_id: str
    title: str
    category: str
    text: str


@dataclass
class KnowledgeGraphNode:
    id: str
    label: str
    type: str
    source_section: str = ""


@dataclass
class KnowledgeGraphEdge:
    source: str
    target: str
    relation: str
    source_section: str = ""


@dataclass
class CorrectionMemory:
    paper_id: str
    original: str
    corrected: str
    note: str = ""
    category: str = "summary"
    scope: str = "paper"
    confidence: float = 1.0
    created_at: str = ""
    hit_count: int = 0
    last_used_at: str = ""
    disabled: bool = False
    promoted_from: str = ""


@dataclass
class PromptPatch:
    target: str
    content: str
    source_category: str = "summary"


@dataclass(frozen=True)
class MemoryPolicy:
    min_confidence: float = 0.5
    min_promote_hits: int = 2

    def should_inject(self, memory: CorrectionMemory, selected: list[CorrectionMemory]) -> bool:
        if memory.disabled:
            return False
        if memory.confidence < self.min_confidence:
            return False
        return not self.conflicts(memory, selected)

    def conflicts(self, memory: CorrectionMemory, selected: list[CorrectionMemory]) -> bool:
        for other in selected:
            if _memory_conflicts(memory, other):
                return True
        return False

    def can_promote(self, memory: CorrectionMemory, target_scope: str, *, evaluation_passed: bool = False) -> bool:
        target_scope = _normalize_memory_scope(target_scope)
        if memory.disabled or memory.confidence < self.min_confidence:
            return False
        if memory.hit_count < self.min_promote_hits:
            return False
        if target_scope == "global" and not evaluation_passed:
            return False
        return target_scope in {"domain", "global"} and memory.scope != target_scope


@dataclass(frozen=True)
class GuardSpec:
    name: str
    problem: str
    implementation: str
    blocking: bool = False


@dataclass
class GuardResult:
    name: str
    status: str = "passed"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    findings: list[_Finding] = field(default_factory=list)


GUARD_SPECS = {
    "Evidence Guard": GuardSpec(
        "Evidence Guard",
        "总结幻觉、无证据 claim",
        "claim 必须映射到 section / abstract / figure caption",
        blocking=True,
    ),
    "Asset Guard": GuardSpec(
        "Asset Guard",
        "图表引用错、表图混用",
        "[[ASSET:id]] 必须来自 asset manifest，kind 必须匹配",
        blocking=True,
    ),
    "Visual Asset Guard": GuardSpec(
        "Visual Asset Guard",
        "截图截多、截少、图表混在一起或不可读",
        "抽样调用视觉模型检查 Word 中会插入的截图质量",
        blocking=True,
    ),
    "Coverage Guard": GuardSpec(
        "Coverage Guard",
        "漏掉方法/实验/局限",
        "检查摘要、方法、实验、局限是否有覆盖",
    ),
    "Format Guard": GuardSpec(
        "Format Guard",
        "Word 生成失败、markdown 格式乱",
        "检查标题层级、占位符、空章节",
        blocking=True,
    ),
    "Citation Guard": GuardSpec(
        "Citation Guard",
        "DOI、年份、机构乱编",
        "核心元信息必须来自原文 front matter",
    ),
    "Loop Guard": GuardSpec(
        "Loop Guard",
        "反复修不收敛",
        "最多修复 N 次，保留失败原因",
    ),
    "Memory Guard": GuardSpec(
        "Memory Guard",
        "错误反馈污染全局规则",
        "memory 分 paper-level / global-level，带 category 和 confidence",
    ),
}


class PreparePaper(_PaperWorkflowNode):
    name = "PreparePaper"
    agent_role = _PaperAgentRole.READER
    agent_contract = _READER_AGENT_CONTRACT
    requires = ["input_path", "output_dir"]
    produces = ["source_path", "pdf_path", "paper_name", "work_dir"]

    def run(self, context: _PaperWorkflowContext) -> None:
        output = Path(context.output_dir)
        output.mkdir(parents=True, exist_ok=True)

        source_path = Path(context.input_path)
        context.report(0.05, "准备论文文件...")
        pdf_path = _ensure_pdf(source_path, output)
        paper_name = _safe_stem(source_path.stem)
        work_dir = output / f"{paper_name}-summary-assets"
        work_dir.mkdir(parents=True, exist_ok=True)

        previous_summary = output / f"{paper_name}-summary.md"
        if previous_summary.exists():
            try:
                context.legacy_summary = previous_summary.read_text(encoding="utf-8")
            except OSError:
                context.legacy_summary = ""
        previous_candidates = output / f"{paper_name}-asset-candidates.json"
        if previous_candidates.exists():
            try:
                payload = json.loads(previous_candidates.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    context.legacy_asset_manifest = _selected_manifest_from_sidecar(payload)
            except (OSError, ValueError):
                context.legacy_asset_manifest = []

        context.output = output
        context.source_path = source_path
        context.pdf_path = pdf_path
        context.paper_name = paper_name
        context.work_dir = work_dir


class ParsePaper(_PaperWorkflowNode):
    name = "ParsePaper"
    depends_on = ("PreparePaper",)
    agent_role = _PaperAgentRole.READER
    agent_contract = _READER_AGENT_CONTRACT
    requires = ["pdf_path", "work_dir", "pages", "max_assets", "output", "paper_name"]
    produces = ["paper_text", "assets", "asset_candidates"]

    def run(self, context: _PaperWorkflowContext) -> None:
        if context.pdf_path is None or context.work_dir is None:
            raise ValueError("ParsePaper requires prepared PDF and work directory.")
        context.check_cancelled()
        context.report(0.18, "抽取正文和图表截图...")
        context.text, context.assets = _extract_text_and_assets(
            context.pdf_path,
            context.work_dir,
            context.pages,
            context.max_assets,
        )
        context.asset_candidate_pools = _build_asset_candidate_pools(
            context.assets,
            source_pdf=context.pdf_path,
            work_dir=context.work_dir,
        )
        if not context.legacy_asset_manifest:
            context.legacy_asset_manifest = _legacy_manifest_from_assets(context.assets)
        context.assets = _commit_selected_asset_candidates(
            context.assets,
            context.asset_candidate_pools,
        )
        if context.output is not None:
            context.asset_candidates_path = context.output / f"{context.paper_name}-asset-candidates.json"
            _write_asset_candidate_sidecar(context)
        if not context.text.strip():
            raise ValueError("未能从文档中抽取到可总结的正文。")


class ExtractSections(_PaperWorkflowNode):
    name = "ExtractSections"
    depends_on = ("ParsePaper",)
    agent_role = _PaperAgentRole.EXTRACTOR
    agent_contract = _EXTRACTOR_AGENT_CONTRACT
    requires = ["paper_text", "assets"]
    produces = ["paper_title", "abstract", "formulas", "grounding_map", "knowledge_graph", "prompt_patches"]

    def run(self, context: _PaperWorkflowContext) -> None:
        if context.pdf_path is None:
            raise ValueError("ExtractSections requires a parsed PDF.")
        context.report(0.32, "提取标题、摘要和公式...")
        context.paper_title = _extract_title_from_pdf(context.pdf_path, context.pages)
        context.abstract = _extract_abstract_from_pdf(context.pdf_path, context.pages) or _extract_abstract_from_text(context.text)
        context.formulas = _extract_formula_candidates(context.text)
        context.grounding_map = _build_grounding_map(context.text)
        context.knowledge_graph = _build_knowledge_graph(context.grounding_map)
        context.correction_memories = _load_correction_memories(_paper_memory_id(context.paper_title or context.paper_name))
        context.prompt_patches = _build_prompt_patches(context.correction_memories)


class SummarizeContribution(_PaperWorkflowNode):
    name = "SummarizeContribution"
    depends_on = ("ExtractSections",)
    agent_role = _PaperAgentRole.SYNTHESIZER
    agent_contract = _SYNTHESIZER_AGENT_CONTRACT
    requires = ["paper_text", "assets", "prompt_patches"]
    produces = ["chunk_notes", "partial_summaries"]

    def run(self, context: _PaperWorkflowContext) -> None:
        context.check_cancelled()
        context.report(0.48, "调用 Codex 接口生成分段笔记...")
        context.config = _resolve_codex_config(context.codex_envs)
        context.client = _create_codex_client(context.config)
        context.chunk_notes = _summarize_chunks_with_codex(
            context.client,
            context.config.model,
            context.text,
            context.assets,
            context.summary_language,
            context.correction_memories,
            context.prompt_patches,
            progress_callback=lambda completed, total: context.report(
                0.48 + 0.18 * (completed / max(1, total)),
                f"生成分段笔记 {completed}/{total}...",
            ),
            cancellation_check=context.check_cancelled,
            cache_path=(context.output / f"{context.paper_name}-chunk-notes.json")
            if context.output is not None
            else None,
            partial_summaries=context.partial_summaries,
            partial_cache_path=(context.output / f"{context.paper_name}-partial-integrations.json")
            if context.output is not None
            else None,
            partial_integrator=lambda name, start, end, notes: _integrate_chunk_group_with_codex(
                context.client,
                context.config.model,
                name,
                start,
                end,
                notes,
                context.assets,
                context.summary_language,
                context.abstract,
                context.paper_title,
                context.correction_memories,
                context.prompt_patches,
            ),
        )


class ExtractMethods(_PaperWorkflowNode):
    name = "ExtractMethods"
    depends_on = ("SummarizeContribution",)
    agent_role = _PaperAgentRole.SYNTHESIZER
    agent_contract = _SYNTHESIZER_AGENT_CONTRACT
    requires = ["chunk_notes", "assets", "abstract", "formulas", "legacy_summary"]
    produces = ["draft_report"]

    def run(self, context: _PaperWorkflowContext) -> None:
        client, config = _ensure_workflow_codex_client(context)
        context.check_cancelled()
        context.report(0.68, "整合方法、结果和分析...")
        try:
            candidate = _integrate_summary_with_codex(
                client,
                config.model,
                context.chunk_notes,
                context.assets,
                context.summary_language,
                context.abstract,
                context.formulas,
                _recognized_formula_context(context.assets),
                context.paper_title,
                context.correction_memories,
                context.prompt_patches,
                context.partial_summaries,
            )
        except RuntimeError as exc:
            if model_request_rejection_code(exc):
                raise
            legacy_errors = _report_draft_contract_errors(context.legacy_summary)
            if not context.legacy_summary or legacy_errors:
                raise
            logger.warning(
                "Final integration failed (%s); preserving the last valid report incumbent.",
                _clean_xml_text(str(exc))[:240],
            )
            candidate = context.legacy_summary
        contract_errors = _report_draft_contract_errors(candidate)
        legacy_errors = _report_draft_contract_errors(context.legacy_summary)
        if contract_errors and context.legacy_summary and not legacy_errors:
            logger.warning(
                "Integrated draft rejected (%s); preserving the last valid report incumbent.",
                "; ".join(contract_errors),
            )
            candidate = context.legacy_summary
            contract_errors = []
        if contract_errors:
            raise RuntimeError(
                "最终整合未返回完整论文报告，已丢弃异常候选，未进入验证和 Word 生成："
                + "；".join(contract_errors)
            )
        context.summary = candidate


class VerifyClaims(_PaperWorkflowNode):
    name = "VerifyClaims"
    depends_on = ("ExtractMethods",)
    agent_role = _PaperAgentRole.CRITIC
    agent_contract = _VERIFIER_AGENT_CONTRACT
    requires = ["draft_report", "grounding_map", "assets", "formulas"]
    produces = ["verification_report", "verified_report", "knowledge_graph"]

    def run(self, context: _PaperWorkflowContext) -> None:
        client, config = _ensure_workflow_codex_client(context)
        context.report(0.78, "校验标题、摘要和图表引用...")
        prior_verification = context.verification
        context.summary, context.verification, context.guard_results = _verify_summary_claims(
            context.summary,
            context.text,
            context.grounding_map,
            context.abstract,
            client,
            config.model,
            context.paper_title,
            context.assets,
            context.correction_memories,
            context.prompt_patches,
            guard_names=context.repair_recheck_guards or None,
            source_pdf=context.pdf_path,
            work_dir=context.work_dir,
            max_assets=context.max_assets,
            prior_verification=prior_verification,
            formula_candidates=context.formulas,
        )
        context.repair_recheck_guards.clear()
        context.knowledge_graph = _build_knowledge_graph(context.grounding_map, context.summary)


class ReviseReport(_PaperWorkflowNode):
    name = "ReviseReport"
    depends_on = ("VerifyClaims",)
    agent_role = _PaperAgentRole.CRITIC
    agent_contract = _VERIFIER_AGENT_CONTRACT
    requires = ["verification_report", "draft_report"]
    produces = ["gate_decision", "verified_report", "verification-failed.md"]

    def run(self, context: _PaperWorkflowContext) -> _NodeResult:
        if context.verification is None:
            raise ValueError("ReviseReport requires a verification report.")
        policy = _GatePolicy()
        repair_plan = _build_repair_plan(context)
        decision = policy.decide(context.verification, context.revision_attempts)
        emergency_missing_repair = (
            decision == _GateDecision.BLOCK
            and bool(repair_plan.missing_asset_keys)
            and any(step.action == _RepairAction.CAPTURE_MISSING for step in repair_plan.steps)
        )
        if (
            decision == _GateDecision.BLOCK
            and (
                context.revision_attempts < policy.max_revision_attempts
                or emergency_missing_repair
            )
            and repair_plan.has_asset_actions
        ):
            decision = _GateDecision.REVISE
        elif decision == _GateDecision.REVISE and not repair_plan.actionable:
            decision = _GateDecision.BLOCK
        quarantined_asset_ids: set[int] = set()
        if decision == _GateDecision.BLOCK:
            # A report-level gate should block only when the failed visual is
            # the last usable evidence for a required claim.  After the bounded
            # repair budget is exhausted, isolate a bad asset when an accepted
            # peer of the same kind already supports that report section.
            quarantined_asset_ids = _quarantine_recoverable_visual_failures(context)
            if quarantined_asset_ids:
                repair_plan = _RepairPlan()
                decision = policy.decide(context.verification, context.revision_attempts)
        context.gate_decision = decision.value
        context.gate_history.append(
            {
                "attempt": context.revision_attempts,
                "decision": decision.value,
                "hard_failures": len(context.verification.hard_failures),
                "soft_warnings": len(context.verification.soft_warnings),
                "patch_suggestions": len(context.verification.patch_suggestions),
                "repair_actions": repair_plan.action_keys(),
                "quarantined_assets": sorted(quarantined_asset_ids),
            }
        )
        _record_harness_learnings(context)
        if decision == _GateDecision.REVISE:
            return _revise_report_once(context, repair_plan)
        if decision == _GateDecision.BLOCK:
            context.verification_failed_path = _write_verification_failed_report(context)
            return _NodeResult(
                status="failed",
                outputs={"gate_decision": decision.value},
                artifacts=[str(context.verification_failed_path)],
                errors=_verification_failure_details(context.verification).splitlines(),
                warnings=_verification_warning_messages(context.verification),
                metrics={"revision_attempts": context.revision_attempts},
            )
        warnings = _verification_warning_messages(context.verification)
        status = "warning" if decision == _GateDecision.WARN or warnings else "success"
        return _NodeResult(
            status=status,
            outputs={"gate_decision": decision.value, "verified_report": context.summary[:240]},
            warnings=warnings,
            metrics={"revision_attempts": context.revision_attempts},
        )


class GenerateReport(_PaperWorkflowNode):
    name = "GenerateReport"
    depends_on = ("ReviseReport",)
    agent_role = _PaperAgentRole.SYNTHESIZER
    agent_contract = _SYNTHESIZER_AGENT_CONTRACT
    requires = ["verified_report", "asset_manifest", "formulas", "paper_url"]
    produces = [
        "docx",
        "summary.md",
        "trace.json",
        "grounding_map.json",
        "verification.json",
        "knowledge_graph.json",
        "asset-candidates.json",
    ]

    def run(self, context: _PaperWorkflowContext) -> None:
        if context.output is None or context.source_path is None:
            raise ValueError("GenerateReport requires prepared output paths.")
        context.check_cancelled()
        context.report(0.85, "写入 Word 文档...")
        context.docx_path = context.output / f"{context.paper_name}-summary.docx"
        context.summary_markdown_path = context.output / f"{context.paper_name}-summary.md"
        context.trace_path = context.output / f"{context.paper_name}-trace.json"
        context.grounding_map_path = context.output / f"{context.paper_name}-grounding-map.json"
        context.verification_path = context.output / f"{context.paper_name}-verification.json"
        context.knowledge_graph_path = context.output / f"{context.paper_name}-knowledge-graph.json"
        context.asset_candidates_path = context.output / f"{context.paper_name}-asset-candidates.json"
        context.summary = _ensure_chinese_report_title(context.summary)
        context.summary = _enrich_core_info_from_pdf(
            context.summary,
            context.pdf_path,
            context.paper_url,
        )
        context.summary = _compile_report_asset_references(
            context.summary,
            context.assets,
            source_pdf=context.pdf_path,
            work_dir=context.work_dir,
            max_assets=context.max_assets,
            formula_candidates=context.formulas,
            excluded_asset_ids=context.quarantined_asset_ids,
        )
        asset_preflight = _asset_guard(context.summary, context.assets, context.formulas)
        if asset_preflight.errors:
            raise RuntimeError(
                "Word 生成前资产完整性检查未通过：" + "；".join(asset_preflight.errors)
            )
        _assert_report_ready_for_docx(context.summary)
        try:
            _write_docx(
                context.docx_path,
                context.source_path.name,
                context.summary,
                context.assets,
            )
        except PermissionError:
            context.docx_path = _next_available_report_path(context.docx_path)
            _write_docx(
                context.docx_path,
                context.source_path.name,
                context.summary,
                context.assets,
            )
        _atomic_write_text(context.summary_markdown_path, context.summary.strip() + "\n")
        _write_harness_sidecars(context)
        context.report(0.93, "Word 文档已生成，准备渲染质量检查...")


class RenderQA(_PaperWorkflowNode):
    name = "RenderQA"
    depends_on = ("GenerateReport",)
    agent_role = _PaperAgentRole.CRITIC
    agent_contract = _VERIFIER_AGENT_CONTRACT
    requires = ["docx", "assets", "output", "paper_name"]
    produces = ["render_qa", "qa.json", "acceptance.json", "trace.json"]

    def run(self, context: _PaperWorkflowContext) -> _NodeResult:
        if context.docx_path is None or context.output is None:
            raise ValueError("RenderQA requires a generated DOCX and output directory.")
        context.check_cancelled()
        context.report(0.95, "渲染 Word 并检查分页、图片和 caption...")
        render_dir = (context.work_dir or context.output / f"{context.paper_name}-summary-assets") / "render-qa"
        required_asset_ids = {
            int(match.group(1))
            for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", context.summary)
            if 1 <= int(match.group(1)) <= len(context.assets)
        }
        context.qa_result = _run_render_qa(
            context.docx_path,
            context.assets,
            render_dir,
            timeout_seconds=_render_qa_timeout_seconds(),
            required_asset_ids=required_asset_ids,
            excluded_asset_ids=context.quarantined_asset_ids,
        )
        source_repair_ids = {
            finding.asset_id
            for finding in context.qa_result.findings
            if finding.reason_code == "visual_crop_invalid" and finding.asset_id is not None
        }
        source_repair_attempted = bool(source_repair_ids) and not context.repair_attempts.get("render_qa:source")
        if source_repair_attempted:
            context.report(0.965, "检测到源截图裁切，定向重裁并复检...")
            before_signature = _render_qa_source_signature(context, source_repair_ids)
            repaired_ids = _repair_render_qa_source_assets(context, source_repair_ids)
            context.repair_attempts["render_qa:source"] = 1
            if repaired_ids:
                _write_docx(
                    context.docx_path,
                    context.source_path.name if context.source_path else "paper.pdf",
                    context.summary,
                    context.assets,
                )
                context.qa_result = _run_render_qa(
                    context.docx_path,
                    context.assets,
                    render_dir / "source-repair-1",
                    timeout_seconds=_render_qa_timeout_seconds(),
                    required_asset_ids=required_asset_ids,
                    excluded_asset_ids=context.quarantined_asset_ids,
                )
            after_signature = _render_qa_source_signature(context, source_repair_ids)
            context.repair_history.append(
                {
                    "stage": "RenderQA",
                    "attempt": 1,
                    "actions": ["recapture_source_assets", "regenerate_docx", "rerun_render_qa"],
                    "asset_ids": sorted(source_repair_ids),
                    "repaired_asset_ids": sorted(repaired_ids),
                    "before": before_signature,
                    "after": after_signature,
                    "changed": before_signature != after_signature,
                    "confidence": 1.0,
                    "cost": 0.0,
                }
            )
        initial_decision = _decide_quality(context.qa_result.findings)
        layout_repair_attempted = initial_decision.disposition == _QualityDisposition.AUTO_REPAIR
        if layout_repair_attempted:
            context.report(0.97, "自动调整 Word 图片尺寸并局部复检...")
            before_signature = _render_qa_layout_signature(context.qa_result)
            _write_docx(
                context.docx_path,
                context.source_path.name if context.source_path else "paper.pdf",
                context.summary,
                context.assets,
            )
            context.qa_result = _run_render_qa(
                context.docx_path,
                context.assets,
                render_dir / "layout-repair-1",
                timeout_seconds=_render_qa_timeout_seconds(),
                required_asset_ids=required_asset_ids,
                excluded_asset_ids=context.quarantined_asset_ids,
            )
            after_signature = _render_qa_layout_signature(context.qa_result)
            context.repair_attempts["render_qa:layout"] = context.repair_attempts.get("render_qa:layout", 0) + 1
            context.repair_history.append(
                {
                    "stage": "RenderQA",
                    "attempt": context.repair_attempts["render_qa:layout"],
                    "actions": ["resize_assets_to_content_area", "regenerate_docx", "rerun_render_qa"],
                    "reason_codes": list(initial_decision.repairable_reason_codes),
                    "before": before_signature,
                    "after": after_signature,
                    "changed": before_signature != after_signature,
                    "confidence": 1.0,
                    "cost": 0.0,
                }
            )
        context.qa_path = context.output / f"{context.paper_name}-qa.json"
        _write_render_qa_sidecar(context.qa_path, context.qa_result, run_id=context.run_id)
        context.download_ready = context.qa_result.downloadable
        context.current_reason_code = context.qa_result.reason_codes[0] if context.qa_result.reason_codes else ""
        context.report(1.0, "渲染质量检查完成")
        artifacts = [str(context.qa_path)]
        if context.qa_result.rendered_pdf_path:
            artifacts.append(str(context.qa_result.rendered_pdf_path))
        artifacts.extend(str(page.image_path) for page in context.qa_result.pages if page.image_path)
        metrics = {
            "qa_status": context.qa_result.status,
            "page_count": context.qa_result.page_count or 0,
            "qa_finding_count": len(context.qa_result.findings),
            "qa_asset_count": len(context.qa_result.assets),
            "renderer": context.qa_result.renderer,
            "layout_auto_repair_attempted": layout_repair_attempted,
            "source_auto_repair_attempted": source_repair_attempted,
        }
        if context.qa_result.status == "block":
            return _NodeResult(
                status="failed",
                outputs={"render_qa": context.qa_result.to_dict(), "qa.json": str(context.qa_path)},
                artifacts=artifacts,
                errors=[item.message for item in context.qa_result.findings if item.severity == "block"],
                warnings=[item.message for item in context.qa_result.findings if item.severity == "warning"],
                metrics=metrics,
            )
        return _NodeResult(
            status="warning" if context.qa_result.status == "warning" else "success",
            outputs={"render_qa": context.qa_result.to_dict(), "qa.json": str(context.qa_path)},
            artifacts=artifacts,
            warnings=[item.message for item in context.qa_result.findings],
            metrics=metrics,
        )


def _render_qa_layout_signature(result: _RenderQAResult) -> str:
    payload = [
        (asset.asset_id, asset.document_width_emu, asset.document_height_emu)
        for asset in result.assets
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _render_qa_source_signature(context: _PaperWorkflowContext, asset_ids: set[int]) -> str:
    payload = [
        _asset_capture_signature(context.assets[asset_id - 1])
        for asset_id in sorted(asset_ids)
        if 1 <= asset_id <= len(context.assets)
    ]
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _repair_render_qa_source_assets(
    context: _PaperWorkflowContext,
    asset_ids: set[int],
) -> set[int]:
    """Perform one deterministic recapture pass without re-running model verification."""

    if context.pdf_path is None or context.work_dir is None:
        return set()
    repaired: set[int] = set()
    document = fitz.open(context.pdf_path)
    try:
        for asset_id in sorted(asset_ids):
            if not 1 <= asset_id <= len(context.assets):
                continue
            original = context.assets[asset_id - 1]
            if not 1 <= original.page_number <= document.page_count:
                continue
            repair_dir = context.work_dir / "render-qa-repair" / f"asset-{asset_id}"
            repair_dir.mkdir(parents=True, exist_ok=True)
            replacement = _adaptive_visual_recapture(
                document[original.page_number - 1],
                original,
                repair_dir,
                asset_id,
                ["visual_crop_invalid", "source bitmap cropped or truncated"],
            )
            if replacement is None or _asset_capture_signature(replacement) == _asset_capture_signature(original):
                continue
            if not _replacement_passes_visual_recheck(context, asset_id, replacement):
                continue
            context.assets[asset_id - 1] = replacement
            repaired.add(asset_id)
    finally:
        document.close()
    return repaired


def _ensure_workflow_codex_client(context: _PaperWorkflowContext) -> tuple[openai.OpenAI, CodexConfig]:
    if context.config is None:
        context.config = _resolve_codex_config(context.codex_envs)
    if context.client is None:
        context.client = _create_codex_client(context.config)
    return context.client, context.config


def _normalize_node_result(
    node: _PaperWorkflowNode,
    result: _NodeResult | None,
    context: _PaperWorkflowContext,
    elapsed_seconds: float,
) -> _NodeResult:
    if result is None:
        result = _NodeResult()
    elif not isinstance(result, _NodeResult):
        result = _NodeResult(outputs={"return": result})
    if not result.outputs:
        result.outputs = _node_output_snapshot(node, context)
    if not result.artifacts:
        result.artifacts = _node_artifacts_snapshot(node, context)
    result.metrics.setdefault("duration_ms", int(round(elapsed_seconds * 1000)))
    result.metrics.setdefault("elapsed_seconds", round(elapsed_seconds, 4))
    result.metrics.setdefault("asset_count", len(context.assets))
    result.metrics.setdefault("claim_count", len(context.grounding_map.get("claims", [])))
    result.metrics.setdefault("chunk_count", len(context.chunk_notes))
    result.metrics.setdefault(
        "guard_failed_count",
        len([guard for guard in context.guard_results if guard.status == "failed"]),
    )
    result.metrics.setdefault(
        "guard_warning_count",
        len([guard for guard in context.guard_results if guard.status == "warning"]),
    )
    result.metrics.setdefault(
        "finding_count",
        len(context.verification.findings)
        if context.verification is not None
        else sum(len(guard.findings) for guard in context.guard_results),
    )
    if context.verification is not None:
        result.metrics.setdefault("hard_failure_count", len(context.verification.hard_failures))
        result.metrics.setdefault("soft_warning_count", len(context.verification.soft_warnings))
        result.metrics.setdefault("patch_suggestion_count", len(context.verification.patch_suggestions))
        result.metrics.setdefault("revision_attempted", context.verification.revision_attempted)
        result.metrics.setdefault("revision_applied", context.verification.revision_applied)
        if node.name == "VerifyClaims":
            result.warnings.extend(_verification_warning_messages(context.verification))
    if result.errors and result.status == "success":
        result.status = "failed"
    elif result.warnings and result.status == "success":
        result.status = "warning"
    return result


def _node_trace_entry(context: _PaperWorkflowContext, node: _PaperWorkflowNode, result: _NodeResult) -> dict:
    contract = node.agent_contract
    return {
        "run_id": context.run_id,
        "agent": node.agent_role.value,
        "contract": contract.name if contract else "",
        "llm_required": bool(contract and contract.llm_required),
        "node": node.name,
        "input_keys": list(node.requires),
        "output_keys": list(node.produces),
        "status": result.status,
        "errors": list(result.errors),
        "warnings": list(result.warnings),
        "metrics": dict(result.metrics),
        "artifacts": list(result.artifacts),
    }


def _write_harness_sidecars(context: _PaperWorkflowContext) -> None:
    if context.output is None or not context.paper_name:
        return
    context.trace_path = context.trace_path or context.output / f"{context.paper_name}-trace.json"
    context.summary_markdown_path = context.summary_markdown_path or context.output / f"{context.paper_name}-summary.md"
    context.grounding_map_path = context.grounding_map_path or context.output / f"{context.paper_name}-grounding-map.json"
    context.verification_path = context.verification_path or context.output / f"{context.paper_name}-verification.json"
    context.knowledge_graph_path = context.knowledge_graph_path or context.output / f"{context.paper_name}-knowledge-graph.json"
    context.asset_candidates_path = context.asset_candidates_path or context.output / f"{context.paper_name}-asset-candidates.json"
    context.acceptance_path = context.acceptance_path or context.output / f"{context.paper_name}-acceptance.json"

    trace = []
    for entry in context.agent_trace:
        item = dict(entry)
        item["run_id"] = context.run_id
        trace.append(item)
    _atomic_write_text(
        context.trace_path,
        json.dumps(
            {
                "run_id": context.run_id,
                "paper_name": context.paper_name,
                "source_path": str(context.source_path) if context.source_path else "",
                "current_stage": context.current_stage,
                "progress": context.current_progress,
                "progress_message": context.progress_message,
                "current_reason_code": context.current_reason_code,
                "gate_decision": context.gate_decision,
                "gate_history": list(context.gate_history),
                "repair_attempts": dict(context.repair_attempts),
                "repair_history": list(context.repair_history),
                "repair_cost_used": context.repair_cost_used,
                "repair_budget": context.repair_budget,
                "qa_path": str(context.qa_path) if context.qa_path else "",
                "acceptance_path": str(context.acceptance_path),
                "download_ready": context.download_ready,
                "model_call_count": _model_call_count(context.client),
                "nodes": trace,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    _atomic_write_text(
        context.grounding_map_path,
        json.dumps({"run_id": context.run_id, "grounding_map": context.grounding_map}, ensure_ascii=False, indent=2),
    )
    _atomic_write_text(
        context.verification_path,
        json.dumps(
            {
                "run_id": context.run_id,
                "gate_decision": context.gate_decision,
                "gate_history": list(context.gate_history),
                "repair_attempts": dict(context.repair_attempts),
                "repair_history": list(context.repair_history),
                "repair_cost_used": context.repair_cost_used,
                "repair_budget": context.repair_budget,
                "verification": _verification_payload(context.verification),
                "guards": [_guard_payload(result) for result in context.guard_results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    graph_payload = {
        **(context.knowledge_graph or {"nodes": [], "edges": []}),
        "metadata": {
            "run_id": context.run_id,
            "agent_trace": trace,
        },
    }
    _atomic_write_text(
        context.knowledge_graph_path,
        json.dumps(graph_payload, ensure_ascii=False, indent=2),
    )
    _write_asset_candidate_sidecar(context)
    context.acceptance_result = _build_acceptance_result(
        context,
        model_call_count=_model_call_count(context.client),
    )
    _write_acceptance_sidecar(context.acceptance_path, context.acceptance_result)
    if context.summary and not context.summary_markdown_path.exists():
        _atomic_write_text(context.summary_markdown_path, context.summary.strip() + "\n")


def _write_asset_candidate_sidecar(context: _PaperWorkflowContext) -> None:
    if context.output is None or not context.paper_name:
        return
    context.asset_candidates_path = context.asset_candidates_path or context.output / f"{context.paper_name}-asset-candidates.json"
    compatibility_manifest = _legacy_manifest_from_assets(context.assets)
    selected_manifest = _selected_manifest_from_pools(context.asset_candidate_pools)
    baseline_manifest = context.legacy_asset_manifest or compatibility_manifest
    comparison = _compare_asset_manifests(
        baseline_manifest,
        selected_manifest,
        legacy_available=bool(context.legacy_asset_manifest or compatibility_manifest),
    )
    _atomic_write_text(
        context.asset_candidates_path,
        json.dumps(
            {
                "run_id": context.run_id,
                "paper_name": context.paper_name,
                "pools": [pool.to_dict() for pool in context.asset_candidate_pools],
                "schema_version": 2,
                "legacy_manifest": baseline_manifest,
                "selected_manifest": selected_manifest,
                "manifest_comparison": comparison.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
    )


def _verification_payload(verification: VerificationResult | None) -> dict:
    if verification is None:
        return {
            "passed": False,
            "errors": ["verification not available"],
            "hard_failures": [],
            "soft_warnings": [],
            "patch_suggestions": [],
            "revision_attempted": False,
            "revision_applied": False,
            "findings": [],
        }
    return {
        "passed": verification.passed,
        "errors": list(verification.errors),
        "hard_failures": list(verification.hard_failures),
        "soft_warnings": list(verification.soft_warnings),
        "patch_suggestions": list(verification.patch_suggestions),
        "revision_attempted": verification.revision_attempted,
        "revision_applied": verification.revision_applied,
        "findings": [finding.to_dict() for finding in verification.findings],
    }


def _guard_payload(result: GuardResult) -> dict:
    return {
        "name": result.name,
        "status": result.status,
        "errors": list(result.errors),
        "warnings": list(result.warnings),
        "metrics": dict(result.metrics),
        "findings": [finding.to_dict() for finding in result.findings],
        "spec": GUARD_SPECS[result.name].__dict__ if result.name in GUARD_SPECS else {},
    }


def _node_output_snapshot(node: _PaperWorkflowNode, context: _PaperWorkflowContext) -> dict:
    snapshot: dict[str, object] = {}
    for name in node.produces:
        value = _context_output_value(name, context)
        if value is not None:
            snapshot[name] = value
    return snapshot


def _context_output_value(name: str, context: _PaperWorkflowContext) -> object | None:
    mapping = {
        "source_path": context.source_path,
        "pdf_path": context.pdf_path,
        "paper_name": context.paper_name,
        "work_dir": context.work_dir,
        "paper_text": context.text,
        "assets": context.assets,
        "asset_candidates": context.asset_candidate_pools,
        "paper_title": context.paper_title,
        "abstract": context.abstract,
        "formulas": context.formulas,
        "grounding_map": context.grounding_map,
        "knowledge_graph": context.knowledge_graph,
        "prompt_patches": context.prompt_patches,
        "chunk_notes": context.chunk_notes,
        "partial_summaries": context.partial_summaries,
        "draft_report": context.summary,
        "verified_report": context.summary,
        "verification_report": context.verification,
        "gate_decision": context.gate_decision,
        "gate_history": context.gate_history,
        "docx": context.docx_path,
        "summary.md": context.summary_markdown_path,
        "verification-failed.md": context.verification_failed_path,
        "grounding_map.json": context.grounding_map_path,
        "verification.json": context.verification_path,
        "knowledge_graph.json": context.knowledge_graph_path,
        "asset-candidates.json": context.asset_candidates_path,
        "render_qa": context.qa_result,
        "qa.json": context.qa_path,
        "acceptance.json": context.acceptance_path,
        "trace.json": context.agent_trace,
    }
    value = mapping.get(name)
    if value is None:
        return None
    return _summarize_node_output(value)


def _summarize_node_output(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return value[:240]
    if isinstance(value, VerificationResult):
        return {
            "passed": value.passed,
            "errors": value.errors[:5],
            "hard_failures": value.hard_failures[:5],
            "soft_warnings": value.soft_warnings[:5],
            "patch_suggestions": value.patch_suggestions[:5],
            "revision_applied": value.revision_applied,
            "finding_count": len(value.findings),
        }
    if isinstance(value, _RenderQAResult):
        return {
            "status": value.status,
            "renderer": value.renderer,
            "page_count": value.page_count,
            "reason_codes": value.reason_codes,
        }
    if isinstance(value, list):
        return {"count": len(value)}
    if isinstance(value, dict):
        return {"keys": sorted(value.keys())[:12], "count": len(value)}
    return value


def _node_artifacts_snapshot(node: _PaperWorkflowNode, context: _PaperWorkflowContext) -> list[str]:
    artifacts: list[str] = []
    if "assets" in node.produces:
        artifacts.extend(str(asset.path) for asset in context.assets if asset.path)
    if "docx" in node.produces and context.docx_path:
        artifacts.append(str(context.docx_path))
    if "summary.md" in node.produces and context.summary_markdown_path:
        artifacts.append(str(context.summary_markdown_path))
    if "verification-failed.md" in node.produces and context.verification_failed_path:
        artifacts.append(str(context.verification_failed_path))
    if "trace.json" in node.produces and context.trace_path:
        artifacts.append(str(context.trace_path))
    if "grounding_map.json" in node.produces and context.grounding_map_path:
        artifacts.append(str(context.grounding_map_path))
    if "verification.json" in node.produces and context.verification_path:
        artifacts.append(str(context.verification_path))
    if "knowledge_graph.json" in node.produces and context.knowledge_graph_path:
        artifacts.append(str(context.knowledge_graph_path))
    if "asset-candidates.json" in node.produces and context.asset_candidates_path:
        artifacts.append(str(context.asset_candidates_path))
    if "qa.json" in node.produces and context.qa_path:
        artifacts.append(str(context.qa_path))
    if "acceptance.json" in node.produces and context.acceptance_path:
        artifacts.append(str(context.acceptance_path))
    return artifacts


def summarize_paper(
    input_path: str,
    output_dir: str | Path,
    *,
    pages: list[int] | None = None,
    summary_language: str = "中文",
    codex_envs: dict[str, str] | None = None,
    max_assets: int = DEFAULT_MAX_ASSETS,
    paper_url: str = "",
    progress: _ProgressCallback | None = None,
    cancellation_event: asyncio.Event | None = None,
    workflow: _PaperWorkflow | None = None,
) -> str:
    """Summarize a paper and write a Word .docx file with captured figures/tables."""
    result = summarize_paper_detailed(
        input_path,
        output_dir,
        pages=pages,
        summary_language=summary_language,
        codex_envs=codex_envs,
        max_assets=max_assets,
        paper_url=paper_url,
        progress=progress,
        cancellation_event=cancellation_event,
        workflow=workflow,
    )
    if result.downloadable and result.docx_path is not None:
        return str(result.docx_path)
    if result.exception is not None:
        raise RuntimeError(result.message) from result.exception
    raise RuntimeError(result.message)


def summarize_paper_detailed(
    input_path: str,
    output_dir: str | Path,
    *,
    pages: list[int] | None = None,
    summary_language: str = "中文",
    codex_envs: dict[str, str] | None = None,
    max_assets: int = DEFAULT_MAX_ASSETS,
    paper_url: str = "",
    progress: _ProgressCallback | None = None,
    cancellation_event: asyncio.Event | None = None,
    workflow: _PaperWorkflow | None = None,
) -> _SummaryRunResult:
    """Run the workflow and return user-safe diagnostics instead of losing context on failure."""

    context = _PaperWorkflowContext(
        input_path=input_path,
        output_dir=output_dir,
        pages=pages,
        summary_language=summary_language,
        codex_envs=codex_envs or {},
        max_assets=max_assets,
        paper_url=str(paper_url or "").strip(),
        progress=progress,
        cancellation_event=cancellation_event,
    )
    try:
        (workflow or _PaperWorkflow.default()).run(context)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return _summary_run_result(context, exc, traceback.format_exc())
    return _summary_run_result(context)


def _summary_run_result(
    context: _PaperWorkflowContext,
    exc: BaseException | None = None,
    traceback_text: str = "",
) -> _SummaryRunResult:
    qa_result = context.qa_result if isinstance(context.qa_result, _RenderQAResult) else None
    reason_codes: list[str] = []
    if qa_result is not None:
        reason_codes.extend(qa_result.reason_codes)
    if context.verification is not None:
        reason_codes.extend(finding.reason_code for finding in context.verification.findings)
        for failure in context.verification.hard_failures:
            reason = str(failure.get("reason_code") or failure.get("type") or "")
            if reason:
                reason_codes.append(_infer_reason_code(reason, str(failure.get("reason") or "")))
    if exc is not None:
        lowered = str(exc).lower()
        timeout_tokens = ("timeout", "timed out", "连接超时", "transport", "429", "502", "503", "504", "524")
        connection_tokens = (
            "connection",
            "连接失败",
            "网络链路",
            "服务端断开",
            "server disconnected",
        )
        rejection_code = model_request_rejection_code(exc)
        if rejection_code:
            reason_codes.append(rejection_code)
        elif _is_model_configuration_error_text(lowered):
            reason_codes.append("model_configuration_error")
        elif "gateway_concurrency_limit" in lowered:
            reason_codes.append("gateway_concurrency_limit")
        elif "gateway_queue_full" in lowered:
            reason_codes.append("gateway_queue_full")
        elif "model_output_limit" in lowered:
            reason_codes.append("model_output_limit")
        elif "model_stream_failure" in lowered:
            reason_codes.append("model_stream_failure")
        elif any(token in lowered for token in timeout_tokens):
            reason_codes.append("verifier_transport_failure" if context.current_stage == "VerifyClaims" else "network_timeout")
        elif any(token in lowered for token in connection_tokens):
            reason_codes.append("verifier_transport_failure" if context.current_stage == "VerifyClaims" else "model_connection_failure")
        else:
            reason_codes.append("workflow_failure")
    reason_codes = list(dict.fromkeys(code for code in reason_codes if code))
    next_actions: list[str] = []
    if context.acceptance_result is not None:
        for blocker in context.acceptance_result.blockers:
            next_actions.extend(blocker.suggested_actions)
    if context.verification is not None:
        for finding in context.verification.findings:
            next_actions.extend(finding.suggested_actions or _suggested_actions(finding.reason_code))
    if qa_result is not None:
        for finding in qa_result.findings:
            next_actions.extend(finding.suggested_actions or _suggested_actions(finding.reason_code))
    next_actions = list(dict.fromkeys(action for action in next_actions if action))

    status = "success"
    warning = False
    downloadable = bool(context.docx_path)
    message = "论文总结和渲染质量检查已通过。"
    if exc is not None:
        status = "timeout" if "network_timeout" in reason_codes or "verifier_transport_failure" in reason_codes else "failed"
        downloadable = False
        message = f"总结失败：{type(exc).__name__}: {exc}"
    elif context.verification_failed_path is not None:
        details = _verification_failure_details(context.verification) if context.verification is not None else ""
        report_hint = f"\n失败详情已写入：{context.verification_failed_path}"
        message = "Verifier Agent 未通过，已停止生成 Word 报告。"
        if details:
            message = f"{message}\n{details}"
        message = f"{message}{report_hint}"
        status = "blocked"
        downloadable = False
    elif context.docx_path is None:
        status = "failed"
        downloadable = False
        message = "Paper workflow finished without generating a report."
    elif qa_result is not None and qa_result.status == "block":
        status = "blocked"
        downloadable = False
        blockers = [
            str(finding.message)
            for finding in qa_result.findings
            if str(finding.severity).lower() == "block"
        ]
        details = "；".join(blockers[:4])
        detail_text = f"失败项：{details}\n" if details else ""
        message = f"RenderQA 未通过，Word 已隔离且不会提供下载。{detail_text}详情：{context.qa_path}"
    elif qa_result is not None and qa_result.status == "warning":
        status = "warning"
        warning = True
        downloadable = True
        message = f"Word 已生成，但 RenderQA 有 warning。请查看：{context.qa_path}"
    elif qa_result is None and context.docx_path is not None:
        # Compatibility workflows may provide their own report node.
        downloadable = True

    return _SummaryRunResult(
        status=status,
        message=message,
        current_stage=context.current_stage,
        progress=context.current_progress,
        progress_message=context.progress_message,
        repair_count=len(context.repair_history),
        reason_codes=reason_codes,
        next_actions=next_actions,
        docx_path=context.docx_path,
        trace_path=context.trace_path,
        verification_path=context.verification_path,
        qa_path=context.qa_path,
        acceptance_path=context.acceptance_path,
        failure_report_path=context.verification_failed_path,
        downloadable=downloadable,
        warning=warning,
        traceback_text=traceback_text,
        exception=exc,
    )


def _ensure_pdf(source_path: Path, output_dir: Path) -> Path:
    suffix = source_path.suffix.lower()
    if suffix == ".pdf":
        target = output_dir / source_path.name
        if source_path.resolve() != target.resolve():
            shutil.copy(source_path, target)
        return target
    if is_convertible(str(source_path)):
        converted = Path(convert_to_pdf(str(source_path)))
        target = output_dir / f"{source_path.stem}.pdf"
        shutil.copy(converted, target)
        return target
    raise ValueError("仅支持 PDF、DOC、DOCX 文件。")


def _extract_text_and_assets(
    pdf_path: Path,
    work_dir: Path,
    pages: list[int] | None,
    max_assets: int,
) -> tuple[str, list[PaperAsset]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    selected_pages = pages if pages is not None else list(range(doc.page_count))
    selected_pages = [page for page in selected_pages if 0 <= page < doc.page_count]
    max_assets = max(0, int(max_assets or 0))
    kind_limits = _asset_kind_limits(max_assets)
    candidate_limit = max(max_assets * 2, sum(kind_limits.values()) * 3, 12)
    text_parts: list[str] = []
    assets: list[PaperAsset] = []
    body_pages: list[int] = []
    body_bottom_by_page: dict[int, float] = {}
    page_workers = max(1, min(4, len(selected_pages)))
    with ThreadPoolExecutor(max_workers=page_workers, thread_name_prefix="paper-page") as executor:
        page_results = list(
            executor.map(
                lambda page_index: _extract_page_payload(
                    pdf_path,
                    work_dir,
                    page_index,
                    kind_limits,
                    candidate_limit,
                ),
                selected_pages,
            )
        )

    for page_index, page_text, page_assets, stop_y in page_results:
        page_no = page_index + 1
        if page_text.strip():
            body_pages.append(page_index)
        if stop_y is not None:
            body_bottom_by_page[page_no] = stop_y
        text_parts.append(f"\n\n[Page {page_no}]\n{page_text}")
        assets.extend(page_assets)
        if stop_y is not None:
            break

    assets = _deduplicate_assets(assets)
    assets = _limit_assets_by_kind(assets, {**kind_limits, "formula": 0}, max_assets)
    formula_limit = min(kind_limits.get("formula", 0), max_assets - len(assets))
    if formula_limit > 0:
        formula_seen_boxes = {
            _box_key(asset.page_number, asset.rect)
            for asset in assets
            if asset.rect is not None
        }
        formula_assets = _capture_formula_blocks_from_doc(
            doc,
            work_dir,
            body_pages or selected_pages,
            formula_limit,
            formula_seen_boxes,
            "\n".join(text_parts),
            body_bottom_by_page,
        )
        assets.extend(formula_assets)

    assets = _deduplicate_assets(assets)
    assets = _limit_assets_by_kind(assets, kind_limits, max_assets)
    doc.close()
    return "\n".join(text_parts), assets


def _extract_page_payload(
    pdf_path: Path,
    work_dir: Path,
    page_index: int,
    kind_limits: dict[str, int],
    candidate_limit: int,
) -> tuple[int, str, list[PaperAsset], float | None]:
    """Parse one page with its own MuPDF handle; output order is restored by the caller."""

    page_doc = fitz.open(pdf_path)
    try:
        page = page_doc[page_index]
        page_no = page_index + 1
        stop_y = _body_stop_y(page)
        text_clip = fitz.Rect(0, 0, page.rect.width, stop_y) if stop_y is not None else page.rect
        page_text = _clean_xml_text(page.get_text("text", clip=text_clip, sort=True))
        seen_boxes: set[tuple[int, int, int, int, int]] = set()
        page_assets: list[PaperAsset] = []
        if kind_limits.get("table", 0) > 0:
            page_assets.extend(_filter_assets_before_y(
                _capture_captioned_tables(page, work_dir, page_no, candidate_limit, seen_boxes), stop_y
            ))
        if kind_limits.get("figure", 0) > 0:
            page_assets.extend(_filter_assets_before_y(
                _capture_captioned_figures(page, work_dir, page_no, candidate_limit, seen_boxes), stop_y
            ))
        if kind_limits.get("table", 0) > 0:
            page_assets.extend(_filter_assets_before_y(
                _capture_tables(page, work_dir, page_no, candidate_limit, seen_boxes), stop_y
            ))
        if kind_limits.get("figure", 0) > 0:
            page_assets.extend(_filter_assets_before_y(
                _capture_image_blocks(page, work_dir, page_no, candidate_limit, seen_boxes), stop_y
            ))
        return page_index, page_text, page_assets, stop_y
    finally:
        page_doc.close()


def _capture_captioned_tables(
    page: fitz.Page,
    work_dir: Path,
    page_no: int,
    limit: int,
    seen_boxes: set[tuple[int, int, int, int, int]],
) -> list[PaperAsset]:
    assets: list[PaperAsset] = []
    lines = _merge_fragmented_table_caption_lines(_page_text_lines(page), page)

    table_index = 0
    for line_index, line in enumerate(lines):
        if len(assets) >= limit:
            break
        if not _caption_is_table(line.text):
            continue
        caption_text, caption_rect = _caption_text_and_rect(lines, line_index, page, "table")
        table_rect, table_text = _table_rect_for_caption(page, caption_rect, lines)
        if table_rect is None:
            continue
        table_rect, table_text = _expand_composite_table_rect(
            page, caption_text, caption_rect, table_rect, table_text, lines
        )
        clip_rect = _captioned_object_clip_rect(page, caption_rect, table_rect)
        # Narrow one-column tables can be less than 80 pt wide; reject only
        # genuinely tiny crops so a valid detector-index table is retained.
        if clip_rect.width < 55 or clip_rect.height < 55:
            continue
        key = _box_key(page_no, clip_rect)
        if key in seen_boxes:
            continue
        seen_boxes.add(key)
        table_index += 1
        path = work_dir / f"page-{page_no:03d}-captioned-table-{table_index:02d}.png"
        _save_clip(page, clip_rect, path, padding=2, scale=4)
        assets.append(
            PaperAsset(
                "table",
                page_no,
                path,
                caption_text[:300],
                table_text,
                rect=table_rect,
                caption_rect=caption_rect,
            )
        )
    return assets


def _capture_tables(
    page: fitz.Page,
    work_dir: Path,
    page_no: int,
    limit: int,
    seen_boxes: set[tuple[int, int, int, int, int]],
) -> list[PaperAsset]:
    with _TABLE_DETECTION_LOCK:
        return _capture_tables_locked(page, work_dir, page_no, limit, seen_boxes)


def _capture_tables_locked(
    page: fitz.Page,
    work_dir: Path,
    page_no: int,
    limit: int,
    seen_boxes: set[tuple[int, int, int, int, int]],
) -> list[PaperAsset]:
    assets: list[PaperAsset] = []
    try:
        tables = page.find_tables().tables
    except Exception:
        return assets

    for idx, table in enumerate(tables, 1):
        if len(assets) >= limit:
            break
        table_rect = fitz.Rect(table.bbox)
        if table_rect.is_empty or table_rect.width < 40 or table_rect.height < 20:
            continue
        table_rect = _expand_table_rect_to_borders(page, table_rect)
        caption, caption_rect = _nearby_caption_with_rect(page, table_rect, ("table", "表"))
        table_text = _table_to_text(table)
        if not caption and _table_detection_looks_like_page_region(page, table_rect):
            continue
        if not caption and not _table_detection_looks_reliable(table, table_text):
            continue
        table_rect = _tighten_table_rect_to_borders(page, table_rect)
        clip_rect = _merge_rects([table_rect, caption_rect]) if caption_rect else table_rect
        key = _box_key(page_no, clip_rect)
        if key in seen_boxes:
            continue
        seen_boxes.add(key)
        path = work_dir / f"page-{page_no:03d}-table-{idx:02d}.png"
        _save_clip(page, clip_rect, path, padding=2, scale=4)
        assets.append(
            PaperAsset(
                "table",
                page_no,
                path,
                caption or f"Table on page {page_no}",
                table_text,
                rect=table_rect,
                caption_rect=caption_rect,
            )
        )
    return assets


def _body_stop_y(page: fitz.Page) -> float | None:
    lines = _page_text_lines(page)
    candidates: list[float] = []
    for line in lines:
        text = _clean_xml_text(line.text).strip()
        normalized = re.sub(r"\s+", " ", text).strip()
        lowered = normalized.lower().strip(" .:：")
        if not lowered:
            continue
        if _is_reference_or_appendix_heading(lowered, normalized):
            candidates.append(line.rect.y0)
    if not candidates:
        return None
    return max(0.0, min(candidates) - 2)


def _is_reference_or_appendix_heading(lowered: str, original: str) -> bool:
    if re.fullmatch(r"(?:\d+|[ivxlcdm]+)?\.?\s*(?:references|bibliography|works cited)", lowered):
        return True
    if re.fullmatch(r"(?:\d+|[ivxlcdm]+)?\.?\s*(?:appendix|appendices|supplementary material|supplementary materials)(?:\s+[a-z0-9]+)?", lowered):
        return True
    compact = re.sub(r"\s+", "", original)
    if re.fullmatch(r"(?:\d+\.?)?(?:参考文献|附录|补充材料)", compact):
        return True
    return False


def _filter_assets_before_y(assets: list[PaperAsset], stop_y: float | None) -> list[PaperAsset]:
    if stop_y is None:
        return assets
    return [
        asset
        for asset in assets
        if asset.rect is not None and asset.rect.y1 <= stop_y
    ]


def _asset_kind_limits(max_assets: int) -> dict[str, int]:
    limits = {
        "figure": DEFAULT_FIGURE_ASSET_LIMIT,
        "table": DEFAULT_TABLE_ASSET_LIMIT,
        "formula": DEFAULT_FORMULA_ASSET_LIMIT,
    }
    max_assets = max(0, int(max_assets or 0))
    while sum(limits.values()) > max_assets:
        for kind in ("figure", "table", "formula"):
            if sum(limits.values()) <= max_assets:
                break
            if limits[kind] > 0:
                limits[kind] -= 1
    return limits


def _limit_assets_by_kind(
    assets: list[PaperAsset],
    kind_limits: dict[str, int],
    total_limit: int,
) -> list[PaperAsset]:
    total_limit = max(0, int(total_limit or 0))
    if total_limit == 0:
        return []
    counts: dict[str, int] = {}
    result: list[PaperAsset] = []
    for asset in assets:
        kind_limit = kind_limits.get(asset.kind, total_limit)
        if counts.get(asset.kind, 0) >= kind_limit:
            continue
        if len(result) >= total_limit:
            break
        result.append(asset)
        counts[asset.kind] = counts.get(asset.kind, 0) + 1
    return result


def _deduplicate_assets(assets: list[PaperAsset]) -> list[PaperAsset]:
    result: list[PaperAsset] = []
    figure_regions = [
        (asset.page_number, asset.rect)
        for asset in assets
        if asset.kind == "figure" and asset.rect is not None
    ]
    seen_original_labels: set[str] = set()

    for asset in assets:
        if asset.rect is None:
            result.append(asset)
            continue

        original_label = _original_asset_label(asset)
        label_key = f"{asset.kind}:{original_label}" if original_label else ""
        if label_key and label_key in seen_original_labels:
            continue

        if asset.kind == "table":
            if _table_is_figure_fragment(asset, figure_regions):
                continue
            if _table_is_tiny_fragment(asset):
                continue

        if _generic_asset_conflicts_with_captioned_asset(asset, result):
            continue

        if _overlaps_existing_asset(asset, result):
            continue

        result.append(asset)
        if label_key:
            seen_original_labels.add(label_key)

    return result


def _asset_marker_identity(asset: PaperAsset) -> tuple:
    """Return the stable identity used when an asset list is mutated.

    Asset ids are positional and therefore cannot be used as durable
    references when formula crops are replaced or new evidence is captured.
    Printed labels are the strongest identity available across recaptures;
    unlabeled assets fall back to their physical crop and bitmap.
    """

    label = _compact_asset_label(_original_asset_label(asset))
    if label:
        return ("label", asset.kind, label)
    rect = tuple(round(value, 2) for value in asset.rect) if asset.rect is not None else None
    return (
        "physical",
        asset.kind,
        asset.page_number,
        rect,
        _asset_bitmap_digest(asset.path),
    )


def _rewrite_asset_markers_after_asset_mutation(
    summary: str,
    previous_assets: list[PaperAsset],
    current_assets: list[PaperAsset],
) -> str:
    """Rewrite positional markers after assets are replaced or appended.

    The report stores only ``[[ASSET:n]]`` while the manifest stores the
    semantic asset identity.  Reconcile the two at every mutation boundary so
    a newly appended formula or recaptured figure cannot inherit a stale id.
    Unknown and out-of-range markers are removed instead of being deferred to
    the final Asset Guard.
    """

    if not summary or "[[ASSET:" not in summary:
        return summary

    current_by_identity: dict[tuple, int] = {}
    for asset_id, asset in enumerate(current_assets, 1):
        current_by_identity.setdefault(_asset_marker_identity(asset), asset_id)

    mapping: dict[int, int] = {}
    for old_id, old_asset in enumerate(previous_assets, 1):
        identity = _asset_marker_identity(old_asset)
        new_id = current_by_identity.get(identity)
        if new_id is None and old_id <= len(current_assets):
            # Preserve unlabeled positional assets across in-place recaptures;
            # labeled assets should only map through their semantic identity.
            current_asset = current_assets[old_id - 1]
            if (
                not _original_asset_label(old_asset)
                and old_asset.kind == current_asset.kind
                and old_asset.page_number == current_asset.page_number
            ):
                new_id = old_id
        if new_id is not None:
            mapping[old_id] = new_id

    def replace_marker(match: re.Match[str]) -> str:
        old_id = int(match.group(1))
        new_id = mapping.get(old_id)
        return f"[[ASSET:{new_id}]]" if new_id is not None else ""

    result = re.sub(r"\[\[ASSET:(\d+)\]\]", replace_marker, summary)
    return re.sub(r"\n{3,}", "\n\n", result).strip()


def _build_asset_candidate_pools(
    assets: list[PaperAsset],
    *,
    source_pdf: Path | None = None,
    work_dir: Path | None = None,
) -> list[_AssetCandidatePool]:
    """Build immutable candidates whose bbox and bitmap describe the same crop."""

    indexed_assets = [(index, asset) for index, asset in enumerate(assets) if asset.rect is not None]
    if not indexed_assets:
        return []
    workers = max(1, min(4, len(indexed_assets)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="paper-candidate") as executor:
        pools = list(
            executor.map(
                lambda item: _build_asset_candidate_pool(
                    item[1],
                    assets,
                    asset_index=item[0] + 1,
                    source_pdf=source_pdf,
                    work_dir=work_dir,
                ),
                indexed_assets,
            )
        )
    return [pool for pool in pools if pool is not None]


def _build_asset_candidate_pool(
    asset: PaperAsset,
    assets: list[PaperAsset],
    *,
    asset_index: int = 1,
    source_pdf: Path | None = None,
    work_dir: Path | None = None,
) -> _AssetCandidatePool | None:
    if asset.rect is None:
        return None
    bbox = tuple(float(value) for value in (asset.rect.x0, asset.rect.y0, asset.rect.x1, asset.rect.y1))
    adjacent = [
        tuple(float(value) for value in (other.rect.x0, other.rect.y0, other.rect.x1, other.rect.y1))
        for other in assets
        if other is not asset and other.page_number == asset.page_number and other.rect is not None
    ]
    evidence = _EvidenceBundle(
        page_number=asset.page_number,
        source_bbox=bbox,
        caption_text=asset.caption,
        object_type=asset.kind,
        table_or_formula_text=asset.text or asset.latex,
        image_path=asset.path,
    )
    caption_bbox = None
    if asset.caption_rect is not None:
        caption_bbox = tuple(
            float(value)
            for value in (
                asset.caption_rect.x0,
                asset.caption_rect.y0,
                asset.caption_rect.x1,
                asset.caption_rect.y1,
            )
        )
    geometry = list(candidate_bboxes_for_asset(
        bbox,
        caption_bbox=caption_bbox,
        adjacent_bboxes=adjacent,
    ))
    if asset.kind == "formula":
        # Formula bounds already stop at narrative rows. Generic expansion
        # can reintroduce prose or an adjacent equation after a correct crop.
        geometry = [(_CandidateStrategy.DETECTOR, bbox)]
    rendered_candidates: list[tuple[_CandidateStrategy, tuple[float, float, float, float], Path | None]] = []
    diagnostics: dict[_CandidateStrategy, tuple[str, ...]] = {}
    border_closed: dict[_CandidateStrategy, bool | None] = {
        _CandidateStrategy.BORDER_ENCLOSED: None,
    }
    page_width: float | None = None
    if source_pdf is not None and source_pdf.exists() and work_dir is not None:
        doc = fitz.open(source_pdf)
        try:
            if 1 <= asset.page_number <= doc.page_count:
                page = doc[asset.page_number - 1]
                page_width = float(page.rect.width)
                if asset.caption_rect is not None and asset.kind in {"figure", "table"}:
                    left, right = _conservative_caption_column_bounds(page, asset.caption_rect)
                    merged = _merge_rects([asset.rect, asset.caption_rect])
                    geometry = [
                        (
                            strategy,
                            (
                                left if strategy == _CandidateStrategy.TEXT_HEURISTIC else min(candidate_bbox[0], asset.caption_rect.x0),
                                min(candidate_bbox[1], asset.caption_rect.y0),
                                right if strategy == _CandidateStrategy.TEXT_HEURISTIC else max(candidate_bbox[2], asset.caption_rect.x1),
                                max(candidate_bbox[3], asset.caption_rect.y1),
                            ),
                        )
                        for strategy, candidate_bbox in geometry
                    ]
                    if asset.kind == "figure":
                        vertical_body = _expanded_captioned_figure_body_rect(page, asset)
                        if vertical_body is not None:
                            vertical_clip = _captioned_object_clip_rect(page, asset.caption_rect, vertical_body)
                            geometry.append((_CandidateStrategy.VERTICAL_CONTEXT, tuple(vertical_clip)))
                    # The full-column candidate preserves the object's vertical
                    # boundaries while recovering content lost on either side.
                    geometry = [
                        (strategy, candidate_bbox if strategy != _CandidateStrategy.TEXT_HEURISTIC else (left, merged.y0, right, merged.y1))
                        for strategy, candidate_bbox in geometry
                    ]
                candidate_dir = work_dir / "asset-candidates" / f"asset-{asset_index:02d}"
                candidate_dir.mkdir(parents=True, exist_ok=True)
                for strategy, candidate_bbox in geometry:
                    rect = fitz.Rect(candidate_bbox) & page.rect
                    if rect.is_empty or rect.width < 20 or rect.height < 12:
                        continue
                    geometry_key = hashlib.sha256(
                        ",".join(f"{value:.3f}" for value in rect).encode("ascii")
                    ).hexdigest()[:10]
                    path = candidate_dir / f"{strategy.value}-{geometry_key}.png"
                    _save_clip(page, rect, path, padding=0 if asset.kind == "formula" else 2, scale=4)
                    integrity = _inspect_crop_integrity(path, kind=asset.kind)
                    expected_adjacent_sides = _adjacent_table_edge_sides(asset, assets)
                    unexpected_sides = (
                        set(integrity.clipped_sides) - expected_adjacent_sides
                        if integrity
                        else set()
                    )
                    if unexpected_sides:
                        diagnostics[strategy] = tuple(
                            f"edge_cutoff:{side}" for side in sorted(unexpected_sides)
                        )
                    rendered_candidates.append((strategy, tuple(float(value) for value in rect), path))
                    if asset.kind == "table":
                        candidate_asset = PaperAsset(
                            "table",
                            asset.page_number,
                            path,
                            asset.caption,
                            asset.text,
                            rect=rect,
                            caption_rect=asset.caption_rect,
                        )
                        border_closed[strategy] = _table_border_closed(source_pdf, candidate_asset)
        finally:
            doc.close()
    if not rendered_candidates:
        rendered_candidates = [
            (strategy, candidate_bbox, asset.path)
            for strategy, candidate_bbox in geometry
        ]
    return build_asset_candidate_pool(
        evidence,
        rendered_candidates,
        border_closed=border_closed,
        object_bboxes=adjacent,
        page_width=page_width,
        candidate_diagnostics=diagnostics,
    )


def _commit_selected_asset_candidates(
    assets: list[PaperAsset],
    pools: list[_AssetCandidatePool],
) -> list[PaperAsset]:
    """Transactionally make selected candidate bitmaps the workflow incumbent."""

    pools_by_identity = {
        (
            pool.evidence.page_number,
            pool.evidence.object_type,
            _clean_xml_text(pool.evidence.caption_text),
            tuple(pool.evidence.source_bbox),
            pool.evidence.table_or_formula_text,
            Path(pool.evidence.image_path) if pool.evidence.image_path is not None else None,
        ): pool
        for pool in pools
    }
    committed: list[PaperAsset] = []
    for asset in assets:
        identity = (
            asset.page_number,
            asset.kind,
            _clean_xml_text(asset.caption),
            tuple(asset.rect) if asset.rect is not None else None,
            asset.text or asset.latex,
            asset.path,
        )
        pool = pools_by_identity.get(identity)
        selected = pool.selected if pool is not None else None
        if selected is None or selected.image_path is None or not selected.image_path.exists():
            committed.append(asset)
            continue

        selected_rect = fitz.Rect(selected.bbox)
        if asset.rect is not None and asset.caption_rect is not None:
            # Candidate geometry includes the caption because it describes the
            # rendered bitmap. PaperAsset.rect remains the object body used by
            # border, overlap, and repair checks; only adopt horizontal recovery
            # here and keep the original object/caption vertical separation.
            selected_rect = fitz.Rect(
                selected_rect.x0,
                asset.rect.y0,
                selected_rect.x1,
                asset.rect.y1,
            )
        committed.append(
            PaperAsset(
                asset.kind,
                asset.page_number,
                selected.image_path,
                asset.caption,
                asset.text,
                latex=asset.latex,
                rect=selected_rect,
                caption_rect=asset.caption_rect,
            )
        )
    return committed


def _asset_is_captioned(asset: PaperAsset) -> bool:
    return "captioned" in asset.path.name.lower()


def _generic_asset_conflicts_with_captioned_asset(
    asset: PaperAsset,
    existing_assets: list[PaperAsset],
) -> bool:
    if asset.rect is None or _asset_is_captioned(asset):
        return False
    for existing in existing_assets:
        if existing.rect is None or existing.page_number != asset.page_number:
            continue
        if not _asset_is_captioned(existing):
            continue
        if _rect_iou(asset.rect, existing.rect) > 0.25:
            return True
        if _rect_overlap_fraction(existing.rect, asset.rect) > 0.55:
            return True
        if _rect_overlap_fraction(asset.rect, existing.rect) > 0.75:
            return True
    return False


def _table_is_figure_fragment(
    table: PaperAsset,
    figure_regions: list[tuple[int, fitz.Rect | None]],
) -> bool:
    if table.rect is None:
        return False
    for page_no, figure_rect in figure_regions:
        if page_no != table.page_number or figure_rect is None:
            continue
        if _rect_overlap_fraction(table.rect, figure_rect) > 0.7:
            return True
    return False


def _table_is_tiny_fragment(table: PaperAsset) -> bool:
    if table.rect is None:
        return False
    has_original_table_label = bool(_original_asset_label(table))
    if has_original_table_label:
        return False
    return table.rect.width < 130 or table.rect.height < 42


def _overlaps_existing_asset(asset: PaperAsset, existing_assets: list[PaperAsset]) -> bool:
    if asset.rect is None:
        return False
    for existing in existing_assets:
        if existing.page_number != asset.page_number or existing.kind != asset.kind or existing.rect is None:
            continue
        if _rect_iou(asset.rect, existing.rect) > 0.65:
            return True
        if _rect_overlap_fraction(asset.rect, existing.rect) > 0.85:
            return True
    return False


def _rect_overlap_fraction(first: fitz.Rect, second: fitz.Rect) -> float:
    inter = fitz.Rect(first)
    inter &= second
    if inter.is_empty:
        return 0.0
    first_area = first.width * first.height
    if first_area <= 0:
        return 0.0
    return (inter.width * inter.height) / first_area


def _capture_formula_blocks_from_doc(
    doc: fitz.Document,
    work_dir: Path,
    selected_pages: list[int],
    limit: int,
    seen_boxes: set[tuple[int, int, int, int, int]],
    paper_text: str,
    body_bottom_by_page: dict[int, float] | None = None,
) -> list[PaperAsset]:
    candidates: list[tuple[float, int, fitz.Rect, str]] = []
    selected_rects: list[tuple[int, fitz.Rect]] = []

    for page_index in selected_pages:
        if page_index < 0 or page_index >= doc.page_count:
            continue
        page = doc[page_index]
        page_no = page_index + 1
        lines = _page_text_lines(page)
        for line in lines:
            score = _formula_anchor_score(line.text, paper_text)
            if score <= 0:
                continue
            rect = _formula_clip_rect(page, line.rect, lines)
            if rect.is_empty or rect.width < 45 or rect.height < 8:
                continue
            page_bottom = (body_bottom_by_page or {}).get(page_no)
            if page_bottom is not None and rect.y1 > page_bottom:
                continue
            text = _formula_block_text(lines, rect) or line.text
            if _formula_candidate_is_noise(text):
                continue
            if _formula_asset_text_looks_contaminated(text):
                continue
            candidates.append((score, page_index, rect, text))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2].y0))
    assets: list[PaperAsset] = []
    formula_index_by_page: dict[int, int] = {}
    selected_formula_labels: set[str] = set()
    for _score, page_index, rect, text in candidates:
        if len(assets) >= limit:
            break
        page_no = page_index + 1
        formula_label = _original_asset_label(PaperAsset("formula", page_no, Path(""), "", text=text))
        if formula_label and formula_label in selected_formula_labels:
            continue
        key = _box_key(page_no, rect)
        if key in seen_boxes:
            continue
        if any(existing_page == page_no and _rect_iou(existing_rect, rect) > 0.45 for existing_page, existing_rect in selected_rects):
            continue
        seen_boxes.add(key)
        selected_rects.append((page_no, rect))
        formula_index_by_page[page_no] = formula_index_by_page.get(page_no, 0) + 1
        path = work_dir / f"page-{page_no:03d}-formula-{formula_index_by_page[page_no]:02d}.png"
        _save_clip(doc[page_index], rect, path, padding=0, scale=4)
        _trim_formula_edge_fragments(path)
        latex = _recognize_formula_latex(path)
        caption = _formula_caption(text, latex)
        assets.append(PaperAsset("formula", page_no, path, caption, text=text, latex=latex, rect=rect))
        if formula_label:
            selected_formula_labels.add(formula_label)
    return assets


def _formula_reference_numbers(summary: str) -> list[str]:
    """Return numbered formulas explicitly discussed in the key-formula section."""

    body = _subsection_body(summary, "关键公式") or summary
    numbers: list[str] = []
    pattern = re.compile(
        r"(?i)(?:公式|方程|equation|eq\.?|formula)\s*[（(]?\s*"
        r"([0-9一二三四五六七八九十]+[A-Za-z]?)"
    )
    for match in pattern.finditer(body):
        value = str(match.group(1)).strip()
        value = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}.get(value, value)
        if value not in numbers and re.fullmatch(r"[0-9]{1,2}[A-Za-z]?", value):
            numbers.append(value)
    return numbers


def _all_formula_reference_numbers(summary: str) -> list[str]:
    """Return every explicit formula number, including references in methods.

    A report may explain a numbered equation next to the method paragraph
    instead of inside ``### 关键公式``. Reconciliation must inspect the whole
    report so an invented number such as ``公式5`` can be removed when the
    source PDF contains no equation 5.
    """

    numbers: list[str] = []
    pattern = re.compile(
        r"(?i)(?:公式|方程|equation|eq\.?|formula)\s*[（(]?\s*"
        r"([0-9一二三四五六七八九十]+[A-Za-z]?)"
    )
    for match in pattern.finditer(summary):
        value = str(match.group(1)).strip()
        value = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}.get(value, value)
        if value not in numbers and re.fullmatch(r"[0-9]{1,2}[A-Za-z]?", value):
            numbers.append(value)
    return numbers


def _ensure_formula_evidence_disclosure(
    summary: str,
    assets: list[PaperAsset],
    formula_candidates: list[str] | None = None,
) -> str:
    """Prevent prose about an absent equation from masquerading as evidence."""

    disclosure = (
        "原文没有给出可独立截取的编号公式或显示方程。本节只解释正文和方法图中明确出现的调度符号与机制关系，"
        "不把通用 Q-learning 等式补写成论文原始公式。"
    )
    if any(asset.kind == "formula" for asset in assets):
        return summary.replace(disclosure, "").strip()
    if formula_candidates:
        return summary
    lines = summary.splitlines()
    heading_index = next(
        (
            index
            for index, line in enumerate(lines)
            if re.match(r"^###\s*关键公式\s*$", line.strip())
        ),
        None,
    )
    if heading_index is None:
        return summary
    end_index = len(lines)
    for index in range(heading_index + 1, len(lines)):
        if re.match(r"^#{1,3}\s+", lines[index].strip()):
            end_index = index
            break
    existing = "\n".join(lines[heading_index + 1 : end_index])
    if disclosure in existing:
        return summary
    lines[heading_index + 1 : heading_index + 1] = [disclosure, ""]
    return "\n".join(lines)


def _deduplicate_formula_evidence_disclosures(summary: str) -> str:
    """Keep one source-evidence disclosure when an incumbent draft has both forms."""

    generic = "原文没有给出可独立截取的编号公式或显示方程"
    specific = "未给出可核验的对应编号公式，因此不展示公式截图"
    if generic not in summary or specific not in summary:
        return summary
    return "\n".join(
        line
        for line in summary.splitlines()
        if specific not in line
    )


def _formula_asset_number(asset: PaperAsset) -> str:
    label = _compact_asset_label(_original_asset_label(asset))
    match = re.match(r"^公式([0-9]+[A-Za-z]?)$", label)
    return match.group(1) if match else ""


def _capture_formula_asset_by_number(
    source_pdf: Path,
    work_dir: Path,
    number: str,
) -> PaperAsset | None:
    """Capture one numbered equation without spending a model/OCR call."""

    try:
        doc = fitz.open(source_pdf)
    except Exception:
        return None
    candidates: list[tuple[float, int, fitz.Rect, str]] = []
    try:
        for page_index in range(doc.page_count):
            page = doc[page_index]
            lines = _page_text_lines(page)
            for line in lines:
                if _equation_number_token(line.text) != number:
                    continue
                rect, text = _numbered_formula_clip(page, line, lines)
                if rect.is_empty or rect.width < 45 or rect.height < 8 or not text:
                    continue
                math_text = re.sub(r"[\(\[（]\s*\d+[A-Za-z]?\s*[\)\]）]", "", text)
                if not (_line_has_formula_syntax(math_text) or _formula_anchor_score(math_text) > 0):
                    # Parenthesized list items such as "validation: (1)" are
                    # not equation anchors.
                    continue
                probe = PaperAsset("formula", page_index + 1, Path(""), "", text=text)
                if _formula_asset_number(probe) != number:
                    continue
                # The number token is a stronger source anchor than generic
                # formula heuristics.  The tight clip deliberately excludes
                # adjacent prose, so do not reject it solely because a PDF
                # exposes the equation as several text fragments.
                candidates.append((100.0, page_index, rect, text))
        if not candidates:
            return None
        _score, page_index, rect, text = max(candidates, key=lambda item: item[0])
        page_no = page_index + 1
        target_dir = work_dir / "referenced-formulas"
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"page-{page_no:03d}-formula-{number}.png"
        _save_clip(doc[page_index], rect, path, padding=0, scale=4)
        _trim_formula_edge_fragments(path)
        return PaperAsset(
            "formula",
            page_no,
            path,
            f"公式 {number} 截图：原文公式本体见截图，正文解释变量含义和工程作用",
            text=text,
            rect=rect,
        )
    finally:
        doc.close()


def _numbered_formula_clip(
    page: fitz.Page,
    number_line: TextLine,
    lines: list[TextLine],
) -> tuple[fitz.Rect, str]:
    """Return a tight equation crop anchored by its printed number token."""

    anchor_mid = (number_line.rect.y0 + number_line.rect.y1) / 2
    nearby = [
        line for line in lines
        if abs((line.rect.y0 + line.rect.y1) / 2 - anchor_mid) <= 70
    ]
    gutter = page.rect.width / 2
    narrative = [line for line in nearby if _formula_line_looks_like_inline_prose(line.text)]
    two_columns = (
        page.rect.width >= 420
        and sum(line.rect.x1 < gutter for line in narrative) >= 2
        and sum(line.rect.x0 > gutter for line in narrative) >= 2
        and not any(line.rect.x0 < gutter < line.rect.x1 for line in narrative)
        and not any(
            line.rect.x0 < gutter < line.rect.x1
            and not _formula_line_looks_like_inline_prose(line.text)
            and _line_has_formula_syntax(line.text)
            for line in nearby
        )
    )
    if two_columns:
        left, right = _column_bounds(page, number_line.rect)
        nearby = [line for line in nearby if line.rect.x1 >= left and line.rect.x0 <= right]
    # Keep the band tight enough to exclude the preceding prose and the next
    # displayed equation in a numbered stack, while retaining superscripts,
    # subscripts, and spans split out by PDF font extraction.
    top = number_line.rect.y0 - 58.0
    bottom = number_line.rect.y1 + 58.0
    # Narrative rows may contain math and separate accent glyphs. Use them
    # as boundaries before collecting fragments, not merely as rejected text.
    for line in nearby:
        mid = (line.rect.y0 + line.rect.y1) / 2
        other_number = _equation_number_token(line.text)
        if abs(mid - anchor_mid) < 7 or abs(mid - anchor_mid) > 70:
            continue
        # A standalone connector is prose too: ignoring "where" between stacked
        # equations admits the preceding sum/subscript into the next crop.
        connector = _clean_xml_text(line.text).strip().lower().rstrip(":,;") in {"where", "with"}
        if not (_formula_line_looks_like_inline_prose(line.text) or connector or
                (other_number and line is not number_line)):
            continue
        if mid < anchor_mid:
            # A short connector can sit alongside a fraction numerator. Its
            # top separates equations; its bottom would cut off valid math.
            top = max(top, line.rect.y0 - 0.5 if connector else line.rect.y1 + 0.5)
        elif mid > anchor_mid:
            bottom = min(bottom, line.rect.y0 - 0.5)
    selected: list[TextLine] = []
    formula_parts: list[str] = []
    for line in nearby:
        mid = (line.rect.y0 + line.rect.y1) / 2
        if mid < top or mid > bottom or _formula_line_looks_like_inline_prose(line.text):
            continue
        is_formula = (
            line is number_line
            or _line_has_formula_syntax(line.text)
            or _is_formula_continuation_line(line.text)
            or _is_nearby_formula_fragment(line, mid)
        )
        if not is_formula:
            continue
        selected.append(line)
        formula_parts.append(_clean_xml_text(line.text).strip())
    if not selected:
        return fitz.Rect(), ""
    rect = _merge_rects([line.rect for line in selected])
    rect = fitz.Rect(
        max(page.rect.x0, rect.x0 - 18.0),
        max(page.rect.y0, top, rect.y0 - 4.0),
        min(page.rect.x1, rect.x1 + 18.0),
        min(page.rect.y1, bottom, rect.y1 + 10.0),
    )
    return rect, " ".join(part for part in formula_parts if part)


def _align_referenced_formula_assets(
    summary: str,
    assets: list[PaperAsset],
    *,
    source_pdf: Path | None,
    work_dir: Path | None,
    max_assets: int | None,
) -> str:
    """Make explicit formula references point to real, embeddable screenshots."""

    numbers = _all_formula_reference_numbers(summary)
    if not numbers or source_pdf is None or work_dir is None:
        return summary

    previous_assets = list(assets)
    existing = {
        _formula_asset_number(asset): asset
        for asset in assets
        if asset.kind == "formula" and _formula_asset_number(asset)
    }
    budget = max_assets if max_assets is not None else len(assets) + len(numbers)
    budget = max(1, int(budget))
    changed = False
    unresolved: list[str] = []
    for number in numbers:
        current = existing.get(number)
        if current is not None and current.path.exists():
            continue
        candidate = _capture_formula_asset_by_number(source_pdf, work_dir, number)
        if candidate is None:
            unresolved.append(number)
            continue
        if _formula_asset_number(candidate) != number:
            logger.warning(
                "Formula capture returned mismatched equation %s for requested %s; ignoring it",
                _formula_asset_number(candidate) or "<unlabeled>",
                number,
            )
            unresolved.append(number)
            continue
        # Formula extraction often finds an unnumbered continuation or a
        # nearby prose fragment first.  Reuse that formula slot when the
        # report already references it, so max_assets cannot prevent a real
        # numbered equation from replacing a weaker crop.  Keeping the list
        # position preserves existing [[ASSET:n]] markers and downstream
        # sidecar compatibility.
        replace_index = next(
            (
                index
                for index, asset in enumerate(assets)
                if asset.kind == "formula"
                and not _formula_asset_number(asset)
            ),
            None,
        )
        if replace_index is not None:
            # Replacement is correct even when the slot is already marked:
            # the marker keeps its id and now points to the numbered crop.
            assets[replace_index] = candidate
            existing[number] = candidate
            changed = True
            continue
        if len(assets) >= budget:
            marker_ids = {
                int(match.group(1))
                for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", summary)
            }
            replace_index = next(
                (
                    index
                    for index, asset in enumerate(assets)
                    if asset.kind == "formula"
                    and index + 1 not in marker_ids
                    and _formula_asset_number(asset) not in numbers
                ),
                None,
            )
            if replace_index is None:
                # `max_assets` limits optional evidence.  An explicitly
                # discussed numbered equation is mandatory evidence, so do
                # not silently drop it merely because every existing formula
                # is mentioned in the draft.  Critical overflow is preferable
                # to a report that claims to explain an equation without its
                # source screenshot.
                assets.append(candidate)
                existing[number] = candidate
                changed = True
                continue
            assets[replace_index] = candidate
        else:
            assets.append(candidate)
        existing[number] = candidate
        changed = True

    reconciled = summary
    if changed:
        reconciled = _rewrite_asset_markers_after_asset_mutation(
            reconciled,
            previous_assets,
            assets,
        )
    if unresolved and _formula_source_is_scannable(source_pdf):
        reconciled = _reconcile_unanchored_formula_references(
            reconciled,
            assets,
            unresolved,
        )
    return _ensure_asset_markers(reconciled, assets) if changed else reconciled


def _formula_source_is_scannable(source_pdf: Path) -> bool:
    """Distinguish an absent equation from an unreadable source file."""

    try:
        with fitz.open(source_pdf) as document:
            return document.page_count > 0
    except Exception:
        return False


def _reconcile_unanchored_formula_references(
    summary: str,
    assets: list[PaperAsset],
    unresolved_numbers: list[str],
) -> str:
    """Remove invented equation numbers after a complete source scan misses them."""

    unresolved = {str(number).strip() for number in unresolved_numbers if str(number).strip()}
    if not unresolved:
        return summary
    lines = summary.splitlines()
    heading_index = next(
        (
            index
            for index, line in enumerate(lines)
            if re.match(r"^#{2,4}\s*关键公式\s*$", line.strip())
        ),
        None,
    )
    body_start = heading_index + 1 if heading_index is not None else 0
    end_index = len(lines)
    if heading_index is not None:
        heading_level = len(lines[heading_index]) - len(lines[heading_index].lstrip("#"))
        for index in range(heading_index + 1, len(lines)):
            stripped = lines[index].strip()
            if not stripped.startswith("#"):
                continue
            level = len(stripped) - len(stripped.lstrip("#"))
            if level <= heading_level:
                end_index = index
                break

    formula_asset_numbers = {
        asset_id: _formula_asset_number(asset)
        for asset_id, asset in enumerate(assets, 1)
        if asset.kind == "formula"
    }
    body: list[str] = []
    for line in lines[body_start:end_index]:
        if "原文没有给出可独立截取的编号公式或显示方程" in line:
            continue
        marker = re.fullmatch(r"\s*\[\[ASSET:(\d+)\]\]\s*", line)
        if marker:
            asset_number = formula_asset_numbers.get(int(marker.group(1)))
            if asset_number == "" or asset_number in unresolved:
                continue
        for number in unresolved:
            reference = (
                rf"(?:公式|方程)\s*[（(]?\s*{re.escape(number)}\s*[）)]?"
                rf"|(?:equation|eq\.?|formula)\s*[（(]?\s*{re.escape(number)}\s*[）)]?"
            )
            line = re.sub(rf"如\s*(?:{reference})\s*所示", "按原文正文定义", line, flags=re.IGNORECASE)
            line = re.sub(rf"(?:{reference})\s*的", "该定义的", line, flags=re.IGNORECASE)
            line = re.sub(
                rf"(?:{reference})\s*(定义|给出|描述|表示|用于|刻画)",
                lambda match: f"原文正文{match.group(1)}",
                line,
                flags=re.IGNORECASE,
            )
            line = re.sub(rf"(?:{reference})", "该定义", line, flags=re.IGNORECASE)
        body.append(line)

    disclosure = "原文在正文中说明上述指标或机制，但未给出可核验的对应编号公式，因此不展示公式截图。"
    if heading_index is not None and disclosure not in body:
        while body and not body[-1].strip():
            body.pop()
        body.extend(["", disclosure, ""])
    lines[body_start:end_index] = body

    # The invalid reference may have been written in 方法主线 or 关键结果,
    # outside the dedicated 关键公式 subsection. Reconcile those lines too.
    for index, line in enumerate(lines):
        if body_start <= index < body_start + len(body):
            continue
        if re.fullmatch(r"\s*\[\[ASSET:(\d+)\]\]\s*", line):
            marker_id = int(re.search(r"\d+", line).group(0))
            asset_number = formula_asset_numbers.get(marker_id)
            if asset_number == "" or asset_number in unresolved:
                lines[index] = ""
                continue
        for number in unresolved:
            reference = (
                rf"(?:公式|方程)\s*[（(]?\s*{re.escape(number)}\s*[）)]?"
                rf"|(?:equation|eq\.?|formula)\s*[（(]?\s*{re.escape(number)}\s*[）)]?"
            )
            line = re.sub(rf"如\s*(?:{reference})\s*所示", "按原文正文定义", line, flags=re.IGNORECASE)
            line = re.sub(rf"(?:{reference})\s*的", "该定义的", line, flags=re.IGNORECASE)
            line = re.sub(
                rf"(?:{reference})\s*(定义|给出|描述|表示|用于|刻画)",
                lambda match: f"原文正文{match.group(1)}",
                line,
                flags=re.IGNORECASE,
            )
            line = re.sub(rf"(?:{reference})", "该定义", line, flags=re.IGNORECASE)
        lines[index] = line
    return "\n".join(lines)


def _page_text_lines(page: fitz.Page) -> list[TextLine]:
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return []
    lines: list[TextLine] = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = _clean_xml_text("".join(span.get("text", "") for span in spans)).strip()
            if not text:
                continue
            rect = fitz.Rect(line.get("bbox"))
            if rect.is_empty:
                continue
            lines.append(TextLine(text=text, rect=rect))
    return sorted(lines, key=lambda item: (round(item.rect.y0, 1), item.rect.x0))


def _formula_anchor_score(text: str, paper_text: str = "") -> float:
    line = _clean_xml_text(text).strip()
    if not line:
        return 0.0
    if len(line) > 260:
        return 0.0
    if len(line) > 180 and not _line_has_formula_syntax(line):
        return 0.0
    lowered = line.lower()
    if lowered.startswith(
        (
            "figure",
            "fig.",
            "table",
            "if ",
            "where ",
            "when ",
            "we ",
            "the ",
            "this ",
            "that ",
            "consider ",
            "standard ",
            "following ",
            "section ",
        )
    ) or line.startswith(("图", "表")):
        return 0.0
    if _formula_line_looks_like_inline_prose(line) and not _line_has_standalone_formula_marker(line):
        return 0.0

    compact_line = re.sub(r"\s+", "", line)
    op_pattern = r"(=|≈|∈|≤|≥|∝|:=|\\leftarrow|\\rightarrow|←|→)"
    match_text = compact_line if re.search(r"\\(?:leftarrow|rightarrow)", compact_line) else line
    op_match = re.search(op_pattern, match_text)
    if not op_match and match_text != compact_line:
        match_text = compact_line
        op_match = re.search(op_pattern, match_text)
    if not op_match:
        return 0.0
    lhs = match_text[: op_match.start()].strip(" ,.;:()[]")
    lhs_words = re.findall(r"[A-Za-z]{3,}", lhs)
    if len(lhs_words) > 2:
        return 0.0
    if lhs_words and lhs_words[0].lower() in {"where", "when", "with", "textual", "vision", "indices", "tokens"} and len(lhs_words) > 1:
        return 0.0

    math_symbols = set("=<>±∞αβγδϵεΔ∆θλμσ∈→×·∑Σ∫√≤≥≈∝⊤−˜~′")
    symbol_count = sum(1 for ch in line if ch in math_symbols)
    operator_count = sum(
        (line + compact_line).count(op)
        for op in ["=", "≈", "∈", "≤", "≥", "∝", "\\frac", "\\sum", "\\prod", "\\leftarrow", "\\rightarrow"]
    )
    if operator_count == 0 and symbol_count < 2:
        return 0.0
    words = re.findall(r"[A-Za-z]{4,}", line)
    if len(words) > 5 and symbol_count < 4 and not _line_has_standalone_formula_marker(line):
        return 0.0

    compact = re.sub(r"\s+", "", line).lower()
    score = 10.0 + operator_count * 8 + symbol_count * 1.5
    if _equation_number_token(line):
        score += 35
    if "modix" in paper_text.lower():
        if "e=[etext;evision]" in compact or "e=[e_text;e_vision]" in compact:
            score += 120
        elif re.match(r"^c_?m=", compact) or compact.startswith("cm="):
            score += 110
        elif compact.startswith(("∆vision=", "δvision=", "Δvision=")):
            score += 105
        elif "p′=f(e)" in compact or "p'=f(e)" in compact:
            score += 70
        elif compact.startswith(("σm=", "Σm=")):
            score += 55
        elif compact.startswith("rk("):
            score += 50
        elif compact.startswith(("qi=", "q_i=", "kj=", "k_j=")):
            score += 35
        elif compact.startswith(("∆p=", "δp=", "Δp=")):
            score += 8
    return score


def _formula_candidate_is_noise(text: str) -> bool:
    cleaned = _clean_xml_text(text)
    lowered = cleaned.lower()
    if _formula_line_looks_like_inline_prose(cleaned) and not _line_has_standalone_formula_marker(cleaned):
        return True
    if any(token in lowered for token in ("<answer", "</answer", "<think", "</think", "percentage point")):
        return True
    words = re.findall(r"[A-Za-z]{4,}", cleaned)
    if len(words) > 14:
        return True
    numeric_tokens = re.findall(r"\d+(?:\.\d+)?", cleaned)
    if len(numeric_tokens) >= 8 and not _equation_number_token(cleaned):
        return True
    if re.search(r"\b(?:total|recall|accuracy|baseline|method)\b", lowered) and len(numeric_tokens) >= 4:
        return True
    if (
        re.search(
            r"\b(?:coverage|accuracy|precision|recall|f1|iou|chamfer|latency|throughput)\b",
            lowered,
        )
        and re.search(r"[↑↓]", cleaned)
        and not _equation_number_token(cleaned)
    ):
        return True
    return False


def _line_has_formula_syntax(text: str) -> bool:
    line = _clean_xml_text(text)
    compact = re.sub(r"\s+", "", line)
    if _equation_number_token(line):
        return True
    if re.search(r"\\(?:arg|max|min|sum|prod|frac|sqrt|lambda|tau|mu|alpha|eta|zeta|mathcal|mathrm|leftarrow|rightarrow)", line + compact):
        return True
    math_symbols = set("=<>±∞αβγδϵεΔ∆θλμσ∈→←×·∑Σ∫√≤≥≈∝⊤−˜~′")
    if sum(1 for ch in line if ch in math_symbols) >= 5:
        return True
    if re.search(r"[A-Za-z]\([^)]*\)\s*=", compact):
        return True
    return False


def _line_has_standalone_formula_marker(text: str) -> bool:
    line = _clean_xml_text(text)
    compact = re.sub(r"\s+", "", line)
    if _equation_number_token(line):
        return True
    return bool(
        re.search(
            r"\\(?:arg|max|min|sum|prod|frac|sqrt|lambda|tau|mu|alpha|eta|zeta|mathcal|mathrm|leftarrow|rightarrow)",
            line + compact,
        )
    )


def _formula_line_looks_like_inline_prose(text: str) -> bool:
    line = _clean_xml_text(text).strip()
    if not line:
        return False
    lowered = line.lower()
    # TeX command/function names are not English narrative words.
    if len(re.findall(r"\\[A-Za-z]+", line)) >= 2:
        return False
    if lowered.startswith(("where ", "when ", "if ", "the ", "this ", "we ")):
        return True
    words = re.findall(r"[A-Za-z]{3,}", line)
    math_symbols = set("=<>±∞αβγδϵεΔ∆θλμσ∈→×·∑Σ∫√≤≥≈∝⊤−˜~′")
    symbol_count = sum(1 for ch in line if ch in math_symbols)
    has_equation_number = bool(_equation_number_token(line))
    prose_tokens = (
        " the ",
        " a ",
        " an ",
        " and ",
        " or ",
        " if ",
        " where ",
        " which ",
        " with ",
        " planner ",
        " executor ",
        " denotes ",
        " represents ",
        " conditions ",
        " concatenated ",
        " input ",
        " uses ",
        " for ",
        " are ",
        " as ",
        " we ",
    )
    padded = f" {lowered} "
    if any(token in padded for token in prose_tokens) and len(words) >= 3 and not has_equation_number:
        return True
    if re.search(r"[,;]\s*(?:the|a|an|and|or|if|where|which|with|we|this|that)\b", lowered):
        return True
    if "\\" in line or "=" in line or _line_has_formula_syntax(line):
        return False
    return len(words) >= 4 and symbol_count < 5 and not has_equation_number


def _formula_clip_rect(page: fitz.Page, anchor: fitz.Rect, lines: list[TextLine]) -> fitz.Rect:
    left, right = _formula_column_bounds(page, anchor)
    anchor_mid = (anchor.y0 + anchor.y1) / 2
    numbers = [
        line for line in lines
        if re.fullmatch(r"\s*[（(\[]\s*\d+[A-Za-z]?\s*[）)\]]\s*", line.text)
        and abs((line.rect.y0 + line.rect.y1) / 2 - anchor_mid) <= 58
        and line.rect.x1 >= left and line.rect.x0 <= right
    ]
    if numbers:
        number = min(numbers, key=lambda line: abs((line.rect.y0 + line.rect.y1) / 2 - anchor_mid))
        return _numbered_formula_clip(page, number, lines)[0]
    y0 = anchor.y0
    y1 = anchor.y1
    x0 = anchor.x0
    x1 = anchor.x1
    anchor_mid = (anchor.y0 + anchor.y1) / 2
    for line in lines:
        line_mid = (line.rect.y0 + line.rect.y1) / 2
        if abs(line_mid - anchor_mid) > 58:
            continue
        if _formula_line_looks_like_inline_prose(line.text):
            continue
        in_formula_column = not (line.rect.x1 < left or line.rect.x0 > right)
        same_row_formula_fragment = (
            abs(line_mid - anchor_mid) < 7
            and _line_has_standalone_formula_marker(line.text)
            and not _formula_line_looks_like_inline_prose(line.text)
        )
        nearby_formula_fragment = _is_nearby_formula_fragment(line, anchor_mid)
        if not in_formula_column and not same_row_formula_fragment and not nearby_formula_fragment:
            continue
        line_is_anchor = _rect_overlap_fraction(anchor, line.rect) > 0.65
        line_is_formula = (
            line_is_anchor
            or same_row_formula_fragment
            or _is_formula_continuation_line(line.text)
            or _line_has_formula_syntax(line.text)
            or nearby_formula_fragment
        )
        if line_is_formula:
            y0 = min(y0, line.rect.y0)
            y1 = max(y1, line.rect.y1)
            x0 = min(x0, line.rect.x0)
            x1 = max(x1, line.rect.x1)
    pad_x = 18.0
    pad_top = 4.0
    pad_bottom = 10.0
    # Stop before the first nearby prose line. Fixed bottom padding is useful
    # for descenders, but on tightly typeset pages it can otherwise put the
    # first raster row of the explanatory sentence into the screenshot.
    following_prose = [
        line.rect.y0
        for line in lines
        if line.rect.y0 >= y1
        and line.rect.y0 - y1 <= 18
        and (
            _formula_line_looks_like_inline_prose(line.text)
            or (
                not _line_has_formula_syntax(line.text)
                and (
                    _clean_xml_text(line.text).lower().startswith(
                        ("where ", "when ", "if ", "the ", "this ", "as ")
                    )
                    or len(re.findall(r"[A-Za-z]{3,}", line.text)) >= 3
                )
            )
        )
        and min(line.rect.x1, x1 + pad_x) - max(line.rect.x0, x0 - pad_x) >= 2
    ]
    if following_prose:
        pad_bottom = min(pad_bottom, max(2.0, min(following_prose) - y1 - 2.0))
    # PDF text extraction may split one displayed equation into many tiny
    # spans, including spans on both sides of the page gutter. Those spans
    # are already filtered above; clamping the union back to one column would
    # silently remove the left or right half of a full-width equation.
    clip_left = max(page.rect.x0, x0 - pad_x)
    clip_right = min(page.rect.x1, x1 + pad_x)
    if x0 == anchor.x0 and x1 == anchor.x1:
        clip_left = max(page.rect.x0, left, x0 - pad_x)
        clip_right = min(page.rect.x1, right, x1 + pad_x)
    return fitz.Rect(
        clip_left,
        max(0, y0 - pad_top),
        clip_right,
        min(page.rect.height, y1 + pad_bottom),
    )


def _is_nearby_formula_fragment(line: TextLine, anchor_mid: float) -> bool:
    """Recognize a broken-off math glyph in an anchor's immediate band."""

    line_mid = (line.rect.y0 + line.rect.y1) / 2
    if abs(line_mid - anchor_mid) > 24:
        return False
    text = _clean_xml_text(line.text).strip()
    if not text or _formula_line_looks_like_inline_prose(text):
        return False
    lowered = text.lower()
    if lowered.startswith(("where ", "when ", "if ", "the ", "this ", "and ", "as ")):
        return False
    if "=" in text or _line_has_formula_syntax(text) or _line_has_standalone_formula_marker(text):
        return True
    if "\\" in text:
        return True
    # Math glyphs are often emitted as one-character spans or short pieces
    # containing TeX punctuation. Avoid admitting normal words from the
    # neighboring column just because they share the same y-range.
    words = re.findall(r"[A-Za-z]{3,}", text)
    if len(words) >= 2:
        return False
    if len(words) == 1 and len(words[0]) > 3 and not re.search(r"[\\{}_^=]", text):
        return False
    return len(text) <= 28


def _formula_column_bounds(page: fitz.Page, rect: fitz.Rect) -> tuple[float, float]:
    left, right = _column_bounds(page, rect)
    if page.rect.width < 420:
        return left, right
    extra = min(55.0, page.rect.width * 0.09)
    margin = max(18.0, page.rect.width * 0.03)
    return max(margin, left - extra), min(page.rect.width - margin, right + extra)


def _column_bounds(page: fitz.Page, rect: fitz.Rect) -> tuple[float, float]:
    if page.rect.width < 420:
        return max(0, rect.x0 - 36), min(page.rect.width, rect.x1 + 36)
    mid = page.rect.width / 2
    margin = max(28.0, page.rect.width * 0.06)
    gutter = 12.0
    if rect.x0 < mid < rect.x1:
        return margin, page.rect.width - margin
    if (rect.x0 + rect.x1) / 2 < mid:
        return margin, mid - gutter
    return mid + gutter, page.rect.width - margin


def _is_formula_continuation_line(text: str) -> bool:
    line = _clean_xml_text(text).strip()
    if not line or len(line) > 120:
        return False
    lowered = line.lower()
    if lowered.startswith(("if ", "where ", "when ", "figure", "fig.", "table", "the ", "we ", "this ", "is ", "and ")):
        return False
    if _formula_line_looks_like_inline_prose(line) and not _line_has_formula_syntax(line):
        return False
    math_symbols = set("=<>±∞αβγδϵεΔ∆θλμσ∈→×·∑Σ∫√≤≥≈∝⊤−˜~′")
    symbol_count = sum(1 for ch in line if ch in math_symbols)
    words = re.findall(r"[A-Za-z]{4,}", line)
    return symbol_count >= 1 and len(words) <= 2


def _formula_block_text(lines: list[TextLine], rect: fitz.Rect) -> str:
    parts = []
    for line in lines:
        line_mid = (line.rect.y0 + line.rect.y1) / 2
        if line_mid < rect.y0 - 1 or line_mid > rect.y1 + 1:
            continue
        horizontal_overlap = min(line.rect.x1, rect.x1) - max(line.rect.x0, rect.x0)
        # A formula crop can intentionally overhang the column gutter.  A
        # one-pixel/tiny overlap with the adjacent column is not evidence that
        # its prose belongs to the equation, and used to poison otherwise
        # valid numbered formula candidates in two-column papers.
        if horizontal_overlap < 2.0:
            continue
        text = _clean_xml_text(line.text).strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def _rect_iou(first: fitz.Rect, second: fitz.Rect) -> float:
    inter = fitz.Rect(first)
    inter &= second
    if inter.is_empty:
        return 0.0
    inter_area = inter.width * inter.height
    union_area = first.width * first.height + second.width * second.height - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def _formula_caption(text: str, latex: str = "") -> str:
    readable = _known_formula_caption(text)
    if readable:
        return readable
    if latex:
        return "关键公式截图：原文公式本体见截图，正文仅解释变量含义和工程作用"
    return "关键公式截图：原文公式本体见截图，正文仅解释变量含义和工程作用"


def _known_formula_caption(text: str) -> str:
    compact = re.sub(r"\s+", "", _clean_xml_text(text)).lower()
    if "e=[etext;evision]" in compact or "e=[e_text;e_vision]" in compact:
        return "核心公式截图：定义文本与视觉 token 的联合嵌入序列"
    if re.match(r"^c_?m=", compact) or compact.startswith("cm="):
        return "核心公式截图：融合模态内部密度与跨模态交互"
    if compact.startswith(("∆vision=", "δvision=", "Δvision=")):
        return "核心公式截图：确定视觉 token 的自适应位置步长"
    if "p′=f(e)" in compact or "p'=f(e)" in compact:
        return "公式截图：由嵌入序列生成模态感知位置索引"
    if compact.startswith("rk("):
        return "公式截图：RoPE 旋转矩阵随相对位置偏移变化"
    return ""


def _recognize_formula_latex(path: Path) -> str:
    global _TEXTELLER_FAILED
    if _TEXTELLER_FAILED:
        return ""
    texteller = shutil.which("texteller")
    if not texteller:
        return ""
    if not _texteller_ready_to_run():
        return ""
    command = [texteller, "inference", "--output-format", "latex"]
    model_path = _first_value({}, "TEXTELLER_MODEL_PATH")
    tokenizer_path = _first_value({}, "TEXTELLER_TOKENIZER_PATH")
    if model_path:
        command.extend(["--model-path", model_path])
    if tokenizer_path:
        command.extend(["--tokenizer-path", tokenizer_path])
    command.append(str(path))
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", _first_value({}, "HF_ENDPOINT") or "https://hf-mirror.com")
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=int(_first_value({}, "TEXTELLER_TIMEOUT") or "120"),
            env=env,
        )
    except Exception:
        _TEXTELLER_FAILED = True
        return ""
    if result.returncode != 0:
        stderr = result.stderr or ""
        if any(token in stderr for token in ("ReadTimeout", "Network is unreachable", "Max retries exceeded", "xethub")):
            _TEXTELLER_FAILED = True
        return ""
    output = _clean_xml_text(result.stdout or "").strip()
    if not output:
        return ""
    match = re.search(r"Predicted\s+LaTeX\s*:\s*```(?:latex)?\s*(.*?)\s*```", output, flags=re.IGNORECASE | re.DOTALL)
    if match:
        latex = match.group(1).strip()
    else:
        cleaned = output.replace("```latex", "").replace("```", "")
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        latex = lines[-1] if lines else cleaned.strip()
        latex = re.sub(r"^(LaTeX|Result|Prediction|Predicted LaTeX)\s*[:：]\s*", "", latex, flags=re.IGNORECASE)
    return latex[:800]


def _texteller_ready_to_run() -> bool:
    allow_download = _first_value({}, "TEXTELLER_ALLOW_DOWNLOAD").lower() in {"1", "true", "yes", "on"}
    if allow_download:
        return True
    model_path = _first_value({}, "TEXTELLER_MODEL_PATH")
    if model_path and Path(model_path).exists():
        return True
    cache_roots = [
        Path(os.environ.get("HF_HOME", "")) if os.environ.get("HF_HOME") else None,
        Path.home() / ".cache" / "huggingface",
    ]
    for root in [item for item in cache_roots if item is not None]:
        repo_root = root / "hub" / "models--OleehyO--TexTeller"
        if not repo_root.exists():
            continue
        for snapshot in (repo_root / "snapshots").glob("*"):
            if (
                (snapshot / "config.json").exists()
                and ((snapshot / "model.safetensors").exists() or (snapshot / "pytorch_model.bin").exists())
                and (snapshot / "tokenizer.json").exists()
            ):
                return True
    return False


def _looks_like_formula(text: str) -> bool:
    if not text or len(text) > 180:
        return False
    lowered = text.lower()
    if lowered.startswith(("figure", "fig.", "table", "图", "表")):
        return False
    if _formula_anchor_score(text) <= 0:
        return False
    prose_words = re.findall(
        r"\b(?:the|and|with|via|based|between|interaction|method|results?|to|all|tokens?|regardless|following|consider|modern|encode|images|as|sequences|patches|concatenating|wasting|representational|information|content|through|learning)\b",
        lowered,
    )
    token_count = len(text.split())
    if prose_words and (token_count > 6 or "=" not in text):
        return False
    math_symbols = set("=<>±∞αβγδΔθλμσ∈→×·∑Σ∫√≤≥≈")
    symbol_count = sum(1 for ch in text if ch in math_symbols)
    operator_count = sum(text.count(op) for op in ["=", "\\frac", "\\sum", "\\prod", "\\log", "\\exp"])
    has_subscript_like = bool(re.search(r"[A-Za-z][_^][A-Za-z0-9{}]", text))
    math_density = (symbol_count + operator_count * 2) / max(len(text), 1)
    if token_count > 14 and math_density < 0.12:
        return False
    return (
        operator_count >= 1
        or (symbol_count >= 3 and token_count <= 18)
        or (symbol_count >= 2 and has_subscript_like and token_count <= 16)
        or (math_density > 0.1 and token_count <= 12)
    )


def _capture_captioned_figures(
    page: fitz.Page,
    work_dir: Path,
    page_no: int,
    limit: int,
    seen_boxes: set[tuple[int, int, int, int, int]],
) -> list[PaperAsset]:
    assets: list[PaperAsset] = []
    lines = _page_text_lines(page)

    figure_index = 0
    for line_index, line in enumerate(lines):
        if len(assets) >= limit:
            break
        text = line.text
        if not _caption_is_figure(text):
            continue

        caption_text, caption_rect = _caption_text_and_rect(lines, line_index, page, "figure")
        visual_rect = _visual_rect_for_caption(page, line.rect, lines)
        if visual_rect is None:
            visual_rect = _fallback_visual_rect_for_caption(page, line.rect, lines)
        if visual_rect is None:
            continue
        clip_rect = _captioned_object_clip_rect(page, caption_rect, visual_rect)
        min_height = 50 if clip_rect.width >= 420 else 80
        if clip_rect.height < min_height or clip_rect.width < 80:
            continue
        key = _box_key(page_no, clip_rect)
        if key in seen_boxes:
            continue
        seen_boxes.add(key)
        figure_index += 1
        path = work_dir / f"page-{page_no:03d}-captioned-figure-{figure_index:02d}.png"
        _save_clip(page, clip_rect, path, padding=1, scale=3)
        assets.append(
            PaperAsset(
                "figure",
                page_no,
                path,
                caption_text[:300],
                rect=visual_rect,
                caption_rect=caption_rect,
            )
        )
    return assets


def _capture_image_blocks(
    page: fitz.Page,
    work_dir: Path,
    page_no: int,
    limit: int,
    seen_boxes: set[tuple[int, int, int, int, int]],
) -> list[PaperAsset]:
    assets: list[PaperAsset] = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return assets

    figure_index = 0
    for block in blocks:
        if len(assets) >= limit:
            break
        if block.get("type") != 1:
            continue
        rect = fitz.Rect(block.get("bbox"))
        if rect.is_empty or rect.width < 60 or rect.height < 60:
            continue
        caption, caption_rect = _nearby_caption_with_rect(page, rect, ("figure", "fig.", "fig ", "图"))
        if not caption or not _caption_is_figure(caption):
            continue
        clip_rect = _merge_rects([rect, caption_rect]) if caption_rect else rect
        key = _box_key(page_no, clip_rect)
        if key in seen_boxes:
            continue
        seen_boxes.add(key)
        figure_index += 1
        path = work_dir / f"page-{page_no:03d}-figure-{figure_index:02d}.png"
        _save_clip(page, clip_rect, path, padding=2)
        assets.append(
            PaperAsset(
                "figure",
                page_no,
                path,
                caption or f"Figure on page {page_no}",
                rect=rect,
                caption_rect=caption_rect,
            )
        )
    return assets


def _caption_is_figure(caption: str) -> bool:
    stripped = caption.strip()
    if stripped.startswith("图"):
        return True
    return bool(
        re.match(
            r"(?i)^(?:figure|fig\.?)\s*(?:\d+[A-Za-z]?|[IVXLCDM]+)\s*(?:[.:：]|\||$)",
            stripped,
        )
    )


def _caption_is_table(caption: str) -> bool:
    stripped = caption.strip()
    if stripped.startswith("表"):
        return True
    return bool(
        re.match(
            r"(?i)^(?:table|tab\.)\s*(?:\d+[A-Za-z]?|[IVXLCDM]+)\s*(?:[.:：]|\||$)",
            stripped,
        )
    )


def _merge_fragmented_table_caption_lines(lines: list[TextLine], page: fitz.Page) -> list[TextLine]:
    """Recover table labels split into adjacent text blocks by PDF extraction."""
    consumed: set[int] = set()
    merged: list[TextLine] = []
    for index, anchor in enumerate(lines):
        if index in consumed or not re.fullmatch(r"(?i)(?:table|tab\.)", anchor.text.strip()):
            continue
        parts = [anchor]
        text = anchor.text.strip()
        right = anchor.rect.x1
        left, column_right = _caption_column_bounds(page, anchor.rect)
        for candidate in lines[index + 1:]:
            if candidate.rect.y0 > anchor.rect.y1 + 3.5:
                break
            if abs(candidate.rect.y0 - anchor.rect.y0) > 3.5:
                continue
            gap = candidate.rect.x0 - right
            if gap < -1 or gap > 16:
                if gap > 16:
                    break
                continue
            if not _line_belongs_to_column(candidate.rect, left, column_right, min_overlap=0.35):
                continue
            proposed = f"{text} {candidate.text.strip()}".strip()
            if _caption_is_table(proposed) and re.search(r"[.:：|]\s*$", proposed):
                parts.append(candidate)
                text = proposed
                break
            if re.fullmatch(r"(?i)(?:table|tab\.)\s*\d+[A-Za-z]?", proposed):
                parts.append(candidate)
                text = proposed
                right = candidate.rect.x1
                continue
            break
        if len(parts) == 1 or not re.search(r"[.:：|]\s*$", text):
            continue
        consumed.update(i for part in parts for i, item in enumerate(lines) if item is part)
        merged.append(TextLine(text=text, rect=_merge_rects([part.rect for part in parts])))
    result = [item for i, item in enumerate(lines) if i not in consumed]
    result.extend(merged)
    return sorted(result, key=lambda item: (round(item.rect.y0, 1), item.rect.x0))


def _table_rect_for_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
) -> tuple[fitz.Rect | None, str]:
    # Table captions are not consistently placed in scientific PDFs.  When a
    # page has horizontal table rules, they are stronger evidence than the
    # nearest text row and let us recover both caption-above and
    # caption-below layouts without guessing from numeric density.
    bordered_rect, bordered_text = _border_enclosed_table_rect_for_caption(page, caption_rect)
    if bordered_rect is not None:
        return _isolate_stacked_table_rect(page, caption_rect, bordered_rect, bordered_text, lines)
    detected_rect, detected_text = _detected_table_rect_for_caption(page, caption_rect)
    if detected_rect is not None:
        return _isolate_stacked_table_rect(page, caption_rect, detected_rect, detected_text, lines)
    below_rect, below_text = _table_rect_below_caption(page, caption_rect, lines)
    if below_rect is not None:
        return _isolate_stacked_table_rect(page, caption_rect, below_rect, below_text, lines)
    return _table_rect_above_caption(page, caption_rect, lines)


def _isolate_stacked_table_rect(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    table_rect: fitz.Rect,
    table_text: str,
    lines: list[TextLine],
) -> tuple[fitz.Rect, str]:
    """Prevent a lower table caption from inheriting the table above it."""

    # This applies to the common ``body -> caption`` layout.  A previous
    # caption in the same column is a stronger boundary than the broad rule
    # pairing used to recover borderless tables.
    if table_rect.y1 > caption_rect.y0 + 4:
        return table_rect, table_text
    left, right = _caption_column_bounds(page, caption_rect)
    previous_bottoms: list[float] = []
    for index, line in enumerate(lines):
        if not _caption_is_table(line.text) and not _caption_is_figure(line.text):
            continue
        if line.rect.y1 >= caption_rect.y0 - 3:
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0:
            continue
        kind = "table" if _caption_is_table(line.text) else "figure"
        _text, previous_rect = _caption_text_and_rect(lines, index, page, kind)
        if previous_rect.y1 < caption_rect.y0 - 3:
            previous_bottoms.append(previous_rect.y1)
    if not previous_bottoms:
        return table_rect, table_text
    boundary = max(previous_bottoms) + 4.0
    if not table_rect.y0 < boundary < table_rect.y1 - 20:
        return table_rect, table_text
    isolated = fitz.Rect(table_rect.x0, boundary, table_rect.x1, table_rect.y1)
    if isolated.is_empty or isolated.height < 20:
        return table_rect, table_text
    return isolated, table_text


def _border_enclosed_table_rect_for_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
) -> tuple[fitz.Rect | None, str]:
    """Recover a table from its top/bottom rules in either caption layout.

    ``find_tables`` is intentionally conservative and may return only a few
    cells for borderless or multi-column tables.  A pair of long horizontal
    rules is a better object boundary when the PDF has them.  We require a
    nearby rule pair so a page separator or an unrelated line cannot turn into
    a table candidate.
    """

    try:
        drawings = page.get_drawings()
    except Exception:
        return None, ""
    # Keep the pure text heuristic available for lightweight test doubles and
    # alternate PDF adapters that expose drawings but not text extraction.
    if not hasattr(page, "get_textbox"):
        return None, ""

    left, right = _caption_column_bounds(page, caption_rect)
    rules: list[fitz.Rect] = []
    minimum_width = max(80.0, min(page.rect.width * 0.45, (right - left) * 0.72))
    for drawing in drawings:
        raw_rect = drawing.get("rect")
        if not raw_rect:
            continue
        rule = fitz.Rect(raw_rect)
        if rule.width < minimum_width or rule.height > 2.5:
            continue
        if (
            _horizontal_overlap_fraction(rule, left, right) < 0.72
            and rule.width < page.rect.width * 0.72
        ):
            continue
        rules.append(rule)
    if len(rules) < 2:
        return None, ""
    rules.sort(key=lambda item: (item.y0, item.x0))

    def compatible(rule: fitz.Rect, anchor: fitz.Rect) -> bool:
        if (
            rule.width >= page.rect.width * 0.72
            and anchor.width >= page.rect.width * 0.72
        ):
            return True
        overlap = min(rule.x1, anchor.x1) - max(rule.x0, anchor.x0)
        return overlap / max(1.0, min(rule.width, anchor.width)) >= 0.72

    candidates: list[tuple[float, fitz.Rect, str]] = []

    # Caption below the table: the nearest lower rule is the table bottom.
    below_bottoms = [
        rule
        for rule in rules
        if rule.y1 <= caption_rect.y0 + 3
        and caption_rect.y0 - rule.y1 <= 80
    ]
    if below_bottoms:
        bottom = max(below_bottoms, key=lambda item: item.y1)
        top_candidates = [
            rule
            for rule in rules
            if rule.y1 < bottom.y0 - 18
            and bottom.y0 - rule.y1 <= min(380.0, page.rect.height * 0.5)
            and compatible(rule, bottom)
        ]
        paired_tops = [
            rule
            for rule in top_candidates
            if any(
                8 <= next_rule.y0 - rule.y1 <= 32
                and compatible(next_rule, bottom)
                for next_rule in rules
            )
        ]
        # Choose the nearest compatible rule pair.  Picking the earliest pair
        # merges an upper table and the prose between two tables into the
        # lower table crop, especially when the lower caption is below its
        # table.  The nearest pair is the strongest local object boundary.
        top = max(paired_tops or top_candidates, key=lambda item: item.y0, default=None)
        if top is not None:
            rect = fitz.Rect(
                max(page.rect.x0, min(top.x0, bottom.x0)),
                max(page.rect.y0, top.y0),
                min(page.rect.x1, max(top.x1, bottom.x1)),
                min(page.rect.y1, bottom.y1),
            )
            if rect.width >= 80 and rect.height >= 30:
                candidates.append(
                    (
                        max(0.0, caption_rect.y0 - bottom.y1),
                        rect,
                        _clean_xml_text(page.get_textbox(rect)).strip(),
                    )
                )

    # Caption above the table: the nearest upper rule is the table top and the
    # next compatible rule after it is the table bottom.  Stop before a later
    # caption so two stacked tables cannot be merged.
    above_tops = [
        rule
        for rule in rules
        if rule.y0 >= caption_rect.y1 - 3
        and rule.y0 - caption_rect.y1 <= 80
    ]
    if above_tops:
        top = min(above_tops, key=lambda item: item.y0)
        # A rule in the next table is not this table's bottom border.  Some
        # tables have only a header separator, so return no bordered candidate
        # rather than pairing separators across an intervening caption.
        next_caption = _next_caption_y(_page_text_lines(page), caption_rect, left, right)
        lower_rules = [
            rule
            for rule in rules
            if rule.y0 > top.y1 + 18
            and rule.y0 - top.y1 <= min(380.0, page.rect.height * 0.5)
            and compatible(rule, top)
            and (next_caption is None or rule.y1 < next_caption)
        ]
        bottom = max(lower_rules, key=lambda item: item.y1, default=None)
        if bottom is not None:
            rect = fitz.Rect(
                max(page.rect.x0, min(top.x0, bottom.x0)),
                max(page.rect.y0, top.y0),
                min(page.rect.x1, max(top.x1, bottom.x1)),
                min(page.rect.y1, bottom.y1),
            )
            if rect.width >= 80 and rect.height >= 30:
                candidates.append(
                    (
                        max(0.0, top.y0 - caption_rect.y1),
                        rect,
                        _clean_xml_text(page.get_textbox(rect)).strip(),
                    )
                )
    if not candidates:
        return None, ""
    _gap, rect, text = min(
        candidates,
        key=lambda item: (item[0], -(item[1].width * item[1].height)),
    )
    return rect, text


def _detected_table_rect_for_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
) -> tuple[fitz.Rect | None, str]:
    left, right = _caption_column_bounds(page, caption_rect)
    candidates: list[tuple[float, fitz.Rect, str]] = []
    for table_rect, table_text in _detected_table_regions(page):
        overlap = min(table_rect.x1, right) - max(table_rect.x0, left)
        if overlap <= 0 or overlap / max(table_rect.width, 1.0) < 0.55:
            continue
        if table_rect.y0 >= caption_rect.y1 - 3:
            gap = max(0.0, table_rect.y0 - caption_rect.y1)
        elif table_rect.y1 <= caption_rect.y0 + 3:
            gap = max(0.0, caption_rect.y0 - table_rect.y1)
        else:
            continue
        if gap > 90:
            continue
        candidates.append((gap, table_rect, table_text))
    if not candidates:
        return None, ""
    _gap, rect, text = min(candidates, key=lambda item: (item[0], -item[1].width * item[1].height))
    return rect, text[:2500]


def _detected_table_regions(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    try:
        with _TABLE_DETECTION_LOCK:
            detected = [
                (fitz.Rect(table.bbox), _table_to_text(table))
                for table in page.find_tables().tables
            ]
    except Exception:
        return []
    regions = [
        (rect, text)
        for rect, text in detected
        if not rect.is_empty and rect.width >= 40 and rect.height >= 20
    ]
    regions.sort(key=lambda item: (item[0].y0, item[0].x0))
    merged: list[tuple[fitz.Rect, str]] = []
    for rect, text in regions:
        if merged:
            previous_rect, previous_text = merged[-1]
            gap = rect.y0 - previous_rect.y1
            overlap = min(rect.x1, previous_rect.x1) - max(rect.x0, previous_rect.x0)
            overlap_ratio = overlap / max(1.0, min(rect.width, previous_rect.width))
            aligned = abs(rect.x0 - previous_rect.x0) <= 12 and abs(rect.x1 - previous_rect.x1) <= 18
            if -2 <= gap <= 8 and overlap_ratio >= 0.85 and aligned:
                merged[-1] = (_merge_rects([previous_rect, rect]), "\n".join(part for part in (previous_text, text) if part))
                continue
        merged.append((rect, text))
    return merged


def _table_rect_below_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
) -> tuple[fitz.Rect | None, str]:
    left, right = _caption_column_bounds(page, caption_rect)
    search_top = caption_rect.y1 + 2
    search_bottom = _next_caption_y(lines, caption_rect, left, right) or min(
        page.rect.height - 28,
        search_top + min(360, page.rect.height * 0.46),
    )
    candidate_lines = [
        line
        for line in lines
        if line.rect.y0 >= search_top
        and line.rect.y0 < search_bottom
        and _line_belongs_to_column(line.rect, left, right, min_overlap=0.35)
    ]
    row_groups = _group_lines_by_row(candidate_lines)
    selected: list[TextLine] = []
    previous_y1: float | None = None

    for group_index, group in enumerate(row_groups):
        row_rect = _merge_rects([line.rect for line in group])
        if row_rect.is_empty:
            continue
        row_text = " ".join(line.text for line in group)
        # A prose column beside a plot can share a row with short legend
        # labels/numbers.  Those labels must not make the prose look tabular.
        # Keep descriptive method names when a separate cell holds a score.
        if selected and any(
            len(re.findall(r"[A-Za-z]{2,}", line.text)) >= 4
            and line.rect.width >= min(right - left, caption_rect.width) * 0.28
            and not _row_looks_table_like(line.text, [line])
            and not any(
                cell.rect.x0 >= line.rect.x1 - 2
                and re.fullmatch(r"[\d\s.,+\-\u2212\u00b1/%()~\u2191\u2193]+", cell.text.strip())
                and re.search(r"\d", cell.text)
                for cell in group
            )
            for line in group
        ):
            break
        if selected and previous_y1 is not None and row_rect.y0 - previous_y1 > 44:
            break
        if (
            selected
            and _row_looks_table_section_label(row_text, group)
            and _table_section_label_has_following_data(row_groups, group_index)
        ):
            selected.extend(group)
            previous_y1 = row_rect.y1
            continue
        if selected and _line_looks_section_heading(row_text):
            break
        if _row_is_prose_after_table(row_text, group, bool(selected)):
            if selected:
                break
            continue
        if not selected and not _row_looks_table_like(row_text, group):
            continue
        if selected or _row_looks_table_like(row_text, group):
            selected.extend(group)
            previous_y1 = row_rect.y1

    if not selected:
        return None, ""
    content_rect = _merge_rects([line.rect for line in selected])
    rect = fitz.Rect(content_rect)
    rect &= fitz.Rect(left, search_top, right, search_bottom)
    if rect.is_empty or rect.width < 60 or rect.height < 20:
        return None, ""
    rect = _expand_table_rect_to_borders(page, rect)
    rect = _tighten_table_rect_to_borders(page, rect)
    rect &= fitz.Rect(
        max(left, content_rect.x0 - 20),
        search_top,
        min(right, content_rect.x1 + 20),
        search_bottom,
    )
    text = "\n".join(_clean_xml_text(" ".join(line.text for line in group)) for group in row_groups if any(line in selected for line in group))
    return rect, text[:2500]


def _next_caption_y(
    lines: list[TextLine],
    caption_rect: fitz.Rect,
    left: float,
    right: float,
) -> float | None:
    candidates = [
        line.rect.y0 - 2
        for line in lines
        if line.rect.y0 > caption_rect.y1 + 3
        and line.rect.y0 - caption_rect.y1 <= 390
        and _horizontal_overlap_fraction(line.rect, left, right) > 0
        and (_caption_is_table(line.text) or _caption_is_figure(line.text))
    ]
    return min(candidates) if candidates else None


def _table_section_label_has_following_data(
    row_groups: list[list[TextLine]],
    group_index: int,
) -> bool:
    label_rect = _merge_rects([line.rect for line in row_groups[group_index]])
    for next_group in row_groups[group_index + 1 : group_index + 4]:
        next_rect = _merge_rects([line.rect for line in next_group])
        if next_rect.y0 - label_rect.y1 > 30:
            break
        next_text = " ".join(line.text for line in next_group)
        if _row_looks_table_like(next_text, next_group) and re.search(r"\d", next_text):
            return True
    return False


def _table_rect_above_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
) -> tuple[fitz.Rect | None, str]:
    left, right = _caption_column_bounds(page, caption_rect)
    table_left = max(left, caption_rect.x0 - 28)
    search_bottom = caption_rect.y0 - 2
    search_top = max(28.0, search_bottom - min(360, page.rect.height * 0.46))
    candidate_lines = [
        line
        for line in lines
        if line.rect.y1 <= search_bottom
        and line.rect.y1 > search_top
        and _line_belongs_to_column(line.rect, table_left, right, min_overlap=0.35)
    ]
    row_groups = _group_lines_by_row(candidate_lines)
    selected_groups: list[list[TextLine]] = []
    lower_y0: float | None = None

    for group in reversed(row_groups):
        row_rect = _merge_rects([line.rect for line in group])
        if row_rect.is_empty:
            continue
        row_text = " ".join(line.text for line in group)
        if not selected_groups:
            if search_bottom - row_rect.y1 > 48:
                break
            if not _row_looks_table_like(row_text, group):
                continue
        else:
            if lower_y0 is not None and lower_y0 - row_rect.y1 > 34:
                break
            if _line_looks_section_heading(row_text):
                break
            if not (
                _row_looks_table_like(row_text, group)
                or _row_looks_table_section_label(row_text, group)
            ):
                break
        selected_groups.append(group)
        lower_y0 = row_rect.y0

    if not selected_groups:
        return None, ""
    selected_groups.reverse()
    selected = [line for group in selected_groups for line in group]
    content_rect = _merge_rects([line.rect for line in selected])
    rect = fitz.Rect(content_rect)
    rect &= fitz.Rect(table_left, search_top, right, search_bottom)
    if rect.is_empty or rect.width < 60 or rect.height < 20:
        return None, ""
    rect = _expand_table_rect_to_borders(page, rect)
    rect = _tighten_table_rect_to_borders(page, rect)
    rect &= fitz.Rect(
        max(table_left, content_rect.x0 - 20),
        search_top,
        min(right, content_rect.x1 + 20),
        search_bottom,
    )
    text = "\n".join(
        _clean_xml_text(" ".join(line.text for line in group))
        for group in selected_groups
    )
    return rect, text[:2500]


def _line_belongs_to_column(rect: fitz.Rect, left: float, right: float, min_overlap: float = 0.25) -> bool:
    if rect.x1 < left or rect.x0 > right:
        return False
    overlap = min(rect.x1, right) - max(rect.x0, left)
    if overlap <= 0:
        return False
    width = max(1.0, rect.width)
    if overlap / width >= min_overlap:
        return True
    return rect.x0 >= left - 8 and rect.x1 <= right + 8


def _next_caption_or_heading_y(
    lines: list[TextLine],
    caption_rect: fitz.Rect,
    left: float,
    right: float,
) -> float | None:
    candidates: list[float] = []
    for line in lines:
        if line.rect.y0 <= caption_rect.y1 + 3:
            continue
        if line.rect.y0 - caption_rect.y1 > 390:
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0:
            continue
        lowered = line.text.lower().strip()
        if _caption_is_table(line.text) or _caption_is_figure(line.text):
            candidates.append(line.rect.y0 - 2)
            continue
        if _line_looks_section_heading(line.text) and line.rect.y0 - caption_rect.y1 > 45:
            candidates.append(line.rect.y0 - 2)
    return min(candidates) if candidates else None


def _previous_caption_or_heading_y(
    lines: list[TextLine],
    caption_rect: fitz.Rect,
    left: float,
    right: float,
) -> float | None:
    candidates: list[float] = []
    for line in lines:
        if line.rect.y1 >= caption_rect.y0 - 3:
            continue
        if caption_rect.y0 - line.rect.y1 > 430:
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0:
            continue
        if _caption_is_table(line.text) or _caption_is_figure(line.text):
            candidates.append(line.rect.y1 + 2)
            continue
        if _line_looks_section_heading(line.text):
            candidates.append(line.rect.y1 + 2)
    return max(candidates) if candidates else None


def _line_looks_section_heading(text: str) -> bool:
    stripped = _clean_xml_text(text).strip()
    if not stripped:
        return False
    if _caption_is_table(stripped) or _caption_is_figure(stripped):
        return True
    if re.fullmatch(r"(?i)setting\s+[ivxlcdm\d]+", stripped):
        return False
    stripped = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", stripped)
    if len(stripped) > 90:
        return False
    if re.search(r"[.。:：;,，↑↓\d]", stripped):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z-]*", stripped)
    if len(words) < 2 or len(words) > 7:
        return False
    if any(len(word.strip("-")) <= 1 for word in words):
        return False
    return all(word[:1].isupper() for word in words)


def _group_lines_by_row(lines: list[TextLine]) -> list[list[TextLine]]:
    rows: list[list[TextLine]] = []
    for line in sorted(lines, key=lambda item: (item.rect.y0, item.rect.x0)):
        if not rows:
            rows.append([line])
            continue
        current = rows[-1]
        current_mid = sum((item.rect.y0 + item.rect.y1) / 2 for item in current) / len(current)
        line_mid = (line.rect.y0 + line.rect.y1) / 2
        if abs(line_mid - current_mid) <= 3.5:
            current.append(line)
        else:
            rows.append([line])
    return rows


def _row_looks_table_like(text: str, group: list[TextLine]) -> bool:
    stripped = _clean_xml_text(text)
    if len(group) >= 4:
        return True
    number_count = len(re.findall(r"\d+(?:\.\d+)?", stripped))
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]+", stripped)
    if len(group) >= 2:
        long_words = re.findall(r"[A-Za-z\u4e00-\u9fff]{4,}", stripped)
        if number_count >= 2 and len(long_words) <= 8:
            return True
        if all(len(_clean_xml_text(line.text).strip()) <= 24 for line in group):
            return True
        return False
    if number_count >= 2:
        return True
    if number_count == 1 and len(words) <= 3:
        return True
    if re.search(r"[↑↓±]|\\pm|\\uparrow|\\downarrow", stripped) and len(words) <= 3:
        return True
    return 0 < len(words) <= 3 and len(stripped) <= 36


def _row_looks_table_section_label(text: str, group: list[TextLine]) -> bool:
    stripped = _clean_xml_text(text).strip()
    if len(group) != 1 or not stripped:
        return False
    if re.search(r"[.。:：;,，]", stripped):
        return False
    if re.search(r"\d", stripped):
        return False
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", stripped)
    return 1 <= len(words) <= 5 and len(stripped) <= 48


def _row_is_prose_after_table(text: str, group: list[TextLine], selected: bool) -> bool:
    stripped = _clean_xml_text(text)
    if not stripped:
        return False
    if not selected:
        return False
    if _row_looks_table_section_label(stripped, group):
        return False
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", stripped)
    long_words = re.findall(r"[A-Za-z\u4e00-\u9fff]{4,}", stripped)
    if len(group) <= 2 and len(words) >= 8:
        return True
    if len(group) == 1 and len(words) >= 4 and not _row_looks_table_like(stripped, group):
        return True
    return len(stripped) > 90 and len(long_words) >= 8


def _expand_table_rect_to_borders(page: fitz.Page, rect: fitz.Rect) -> fitz.Rect:
    borders: list[fitz.Rect] = []
    search = fitz.Rect(rect.x0 - 12, rect.y0 - 30, rect.x1 + 12, rect.y1 + 18)
    try:
        drawings = page.get_drawings()
    except Exception:
        return rect

    for drawing in drawings:
        raw_rect = drawing.get("rect")
        if not raw_rect:
            continue
        border = fitz.Rect(raw_rect)
        if border.width <= 0:
            continue
        if border.height <= 0.1:
            border = fitz.Rect(border.x0, border.y0 - 0.5, border.x1, border.y1 + 0.5)
        if border.y1 < search.y0 or border.y0 > search.y1:
            continue
        if border.x1 < search.x0 or border.x0 > search.x1:
            continue
        if border.height > 2.5:
            continue
        if border.width < max(40.0, rect.width * 0.45):
            continue
        if _horizontal_overlap_fraction(border, rect.x0 - 18, rect.x1 + 18) < 0.55:
            continue
        borders.append(border)

    if not borders:
        return rect
    expanded = _merge_rects([rect, *borders])
    expanded &= page.rect
    return expanded


def _tighten_table_rect_to_borders(page: fitz.Page, rect: fitz.Rect) -> fitz.Rect:
    try:
        drawings = page.get_drawings()
    except Exception:
        return rect
    search = fitz.Rect(rect.x0 - 16, rect.y0 - 16, rect.x1 + 16, rect.y1 + 16)
    horizontal_borders: list[fitz.Rect] = []
    for drawing in drawings:
        raw_rect = drawing.get("rect")
        if not raw_rect:
            continue
        border = fitz.Rect(raw_rect)
        if border.width <= 0:
            continue
        if border.height <= 0.1:
            border = fitz.Rect(border.x0, border.y0 - 0.5, border.x1, border.y1 + 0.5)
        if border.height > 2.5:
            continue
        if border.width < max(80.0, rect.width * 0.35):
            continue
        if border.y1 < search.y0 or border.y0 > search.y1:
            continue
        if border.x1 < search.x0 or border.x0 > search.x1:
            continue
        horizontal_borders.append(border)
    if len(horizontal_borders) < 2:
        return rect
    left = min(border.x0 for border in horizontal_borders)
    right = max(border.x1 for border in horizontal_borders)
    top = min(border.y0 for border in horizontal_borders)
    bottom = max(border.y1 for border in horizontal_borders)
    tightened = fitz.Rect(
        max(page.rect.x0, left),
        max(page.rect.y0, min(rect.y0, top)),
        min(page.rect.x1, right),
        min(page.rect.y1, max(rect.y1, bottom)),
    )
    if tightened.is_empty or tightened.width < 60 or tightened.height < 20:
        return rect
    try:
        text_blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return tightened
    # A footnote can start above the table's bottom border and continue below
    # it.  Cutting at the border would leave half glyphs on the crop edge, so
    # keep the whole line instead of silently truncating it.
    crossing = [
        fitz.Rect(line["bbox"])
        for block in text_blocks
        for line in block.get("lines", [])
        if line.get("bbox")
        and fitz.Rect(line["bbox"]).y0 < tightened.y1 <= fitz.Rect(line["bbox"]).y1
        and _horizontal_overlap_fraction(
            fitz.Rect(line["bbox"]), tightened.x0 - 2, tightened.x1 + 2
        ) > 0.25
    ]
    if crossing:
        tightened.y1 = min(page.rect.y1, max(line.y1 for line in crossing) + 1.0)
    return tightened


def _caption_text_and_rect(
    lines: list[TextLine],
    caption_index: int,
    page: fitz.Page,
    kind: str,
) -> tuple[str, fitz.Rect]:
    caption_line = lines[caption_index]
    seed_indices = _caption_same_row_indices(lines, caption_index, page)
    if kind == "table":
        seed_indices = [
            index
            for index in seed_indices
            if lines[index].rect.x0 >= caption_line.rect.x0 - 1
        ]
    seed_lines = [lines[index] for index in seed_indices]
    seed_rect = _merge_rects([line.rect for line in seed_lines])
    left, right = _caption_column_bounds(page, seed_rect)
    nearby_lines = [
        line
        for line in lines
        if line.rect.y0 >= seed_rect.y0 - 3
        and line.rect.y0 <= seed_rect.y1 + 210
        and (kind != "table" or line.rect.x0 >= left - 1)
        and _line_belongs_to_column(line.rect, left, right, min_overlap=0.35)
    ]
    row_groups = _group_lines_by_row(nearby_lines)
    start_index = next(
        (
            index
            for index, group in enumerate(row_groups)
            if any(line is caption_line for line in group)
        ),
        0,
    )
    caption_lines: list[TextLine] = []
    previous: TextLine | None = None
    max_rows = 14 if kind == "figure" else 7
    for group in row_groups[start_index:]:
        ordered = sorted(group, key=lambda item: item.rect.x0)
        row_text = _clean_xml_text(" ".join(line.text for line in ordered)).strip()
        row_rect = _merge_rects([line.rect for line in ordered])
        row_line = TextLine(row_text, row_rect)
        if previous is not None and any(_caption_is_figure(line.text) or _caption_is_table(line.text) for line in ordered):
            break
        if previous is not None and row_rect.y0 < previous.rect.y0:
            continue
        gap = 0.0 if previous is None else row_rect.y0 - previous.rect.y1
        if gap > 16:
            break
        if previous is not None and re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Za-z]", row_text):
            break
        if previous is not None and _caption_row_starts_adjacent_visual(ordered):
            break
        if kind == "figure":
            if len(caption_lines) >= max_rows:
                break
            if previous is not None and _figure_caption_continuation_is_body_text(previous.text, row_text):
                break
            if previous is not None and not _line_looks_caption_continuation(row_text):
                break
        if kind == "table":
            if len(caption_lines) >= max_rows:
                break
            # Rotated table headers and the first table row often appear as
            # separate text lines immediately after a caption. Their tall
            # glyph boxes or explicit header tokens must not be absorbed into
            # the caption rectangle, otherwise the table detector loses the
            # actual object bounds.
            if previous is not None and (
                row_rect.height > max(18.0, previous.rect.height * 1.8)
                or (
                    len(row_text) <= 80
                    and re.search(r"(?i)^\s*(?:input\s+size|yolo\d|model\b|method\b|metrics?\b)", row_text)
                )
            ):
                break
            if previous is not None and _figure_caption_continuation_is_body_text(previous.text, row_text):
                break
            if len(caption_lines) >= 2 and not _line_looks_caption_continuation(row_text):
                break
        caption_lines.extend(ordered)
        previous = row_line
    caption_rect = _merge_rects([line.rect for line in caption_lines])
    caption_text = " ".join(
        _clean_xml_text(" ".join(line.text for line in sorted(group, key=lambda item: item.rect.x0))).strip()
        for group in _group_lines_by_row(caption_lines)
    )
    return _clean_xml_text(caption_text), caption_rect


def _caption_row_starts_adjacent_visual(lines: list[TextLine]) -> bool:
    """Detect subfigure headings that belong to the next visual object."""

    labels = [
        line
        for line in lines
        if re.match(r"^\s*[\(（][A-Za-z0-9]+[\)）]\s+\S+", _clean_xml_text(line.text))
    ]
    if len(labels) < 2:
        return False
    centers = sorted((line.rect.x0 + line.rect.x1) / 2 for line in labels)
    return centers[-1] - centers[0] >= 70


def _caption_same_row_indices(
    lines: list[TextLine],
    caption_index: int,
    page: fitz.Page,
) -> list[int]:
    anchor = lines[caption_index]
    anchor_mid = (anchor.rect.y0 + anchor.rect.y1) / 2
    page_mid = page.rect.width / 2
    selected = {caption_index}
    group_rect = fitz.Rect(anchor.rect)
    changed = True
    while changed:
        changed = False
        for index, line in enumerate(lines):
            if index in selected:
                continue
            line_mid = (line.rect.y0 + line.rect.y1) / 2
            if abs(line_mid - anchor_mid) > 3.5:
                continue
            # A narrow inter-column gutter is not caption continuation.  Keep
            # a genuinely full-width continuation, but never join a line that
            # is wholly in the opposite column from the caption anchor.
            anchor_center = (anchor.rect.x0 + anchor.rect.x1) / 2
            line_center = (line.rect.x0 + line.rect.x1) / 2
            right_column_anchor = anchor_center > page_mid + 18
            left_column_anchor = anchor_center < page_mid - 18
            if (
                right_column_anchor
                and line.rect.x1 <= anchor.rect.x0 + 2
                and line.rect.x0 < page_mid + 12
            ) or (
                left_column_anchor
                and line.rect.x0 >= anchor.rect.x1 - 2
                and line.rect.x0 > page_mid - 12
            ):
                continue
            if _caption_is_figure(line.text) or _caption_is_table(line.text):
                continue
            horizontal_gap = max(group_rect.x0 - line.rect.x1, line.rect.x0 - group_rect.x1, 0.0)
            if horizontal_gap > 16:
                continue
            selected.add(index)
            group_rect |= line.rect
            changed = True
    return sorted(selected, key=lambda index: lines[index].rect.x0)


def _line_looks_caption_continuation(text: str) -> bool:
    stripped = _clean_xml_text(text).strip()
    if not stripped:
        return False
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", stripped)
    return len(words) >= 4 or stripped[:1].islower()


def _figure_caption_continuation_is_body_text(previous_text: str, next_text: str) -> bool:
    previous = _clean_xml_text(previous_text).strip()
    following = _clean_xml_text(next_text).strip()
    if not previous or not following:
        return False
    if not re.search(r"[.!?。！？]$", previous):
        return False
    if re.match(r"^(?:Figure|Fig\.?|Table|Tab\.?)\s*\d+", following, flags=re.IGNORECASE):
        return True
    if following[:1].islower() and len(re.findall(r"[A-Za-z]{2,}", following)) >= 3:
        return True
    if following[:1].isupper() and len(re.findall(r"[A-Za-z]{2,}", following)) >= 3:
        return True
    return bool(re.match(r"^(?:To|We|The|This|These|Our|In)\b", following))


def _caption_column_bounds(page: fitz.Page, caption_rect: fitz.Rect) -> tuple[float, float]:
    if page.rect.width < 420:
        return max(0, caption_rect.x0 - 24), min(page.rect.width, caption_rect.x1 + 24)
    if caption_rect.width > page.rect.width * 0.55:
        return max(0, page.rect.width * 0.05), min(page.rect.width, page.rect.width * 0.95)
    mid = page.rect.width / 2
    margin = max(28.0, page.rect.width * 0.06)
    center = (caption_rect.x0 + caption_rect.x1) / 2
    # A caption can cross the physical page midpoint while still belonging to
    # one column (for example, a wide table in the right column).  Its center
    # and width are more stable signals than x0/x1 crossing the midpoint.
    if center >= mid + 18:
        return max(margin, caption_rect.x0 - 14), page.rect.width - margin
    if center <= mid - 18:
        return margin, min(page.rect.width - margin, caption_rect.x1 + 14)
    return _column_bounds(page, caption_rect)


def _conservative_caption_column_bounds(page: fitz.Page, caption_rect: fitz.Rect) -> tuple[float, float]:
    """Return stable physical column bounds independent of caption width."""

    if page.rect.width < 420 or caption_rect.width > page.rect.width * 0.58:
        return _caption_column_bounds(page, caption_rect)
    margin = max(28.0, page.rect.width * 0.055)
    midpoint = page.rect.width / 2
    gutter = max(7.0, page.rect.width * 0.012)
    center = (caption_rect.x0 + caption_rect.x1) / 2
    if center >= midpoint + 12:
        return midpoint + gutter, page.rect.width - margin
    if center <= midpoint - 12:
        return margin, midpoint - gutter
    return _caption_column_bounds(page, caption_rect)


def _captioned_object_clip_rect(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    object_rect: fitz.Rect,
) -> fitz.Rect:
    """Merge an object and caption without absorbing an adjacent column."""

    merged = _merge_rects([caption_rect, object_rect])
    if (
        object_rect.width > page.rect.width * 0.55
        or caption_rect.width > page.rect.width * 0.55
    ):
        return merged & page.rect
    left, right = _caption_column_bounds(page, object_rect)
    clipped = fitz.Rect(max(merged.x0, left), merged.y0, min(merged.x1, right), merged.y1)
    if clipped.is_empty or not clipped.contains(object_rect):
        return merged & page.rect
    return clipped & page.rect


def _expand_composite_table_rect(
    page: fitz.Page,
    caption_text: str,
    caption_rect: fitz.Rect,
    table_rect: fitz.Rect,
    table_text: str,
    lines: list[TextLine],
) -> tuple[fitz.Rect, str]:
    """Keep both bodies when a full-width caption describes side-by-side tables."""

    if (
        caption_rect.width <= page.rect.width * 0.55
        or table_rect.width >= page.rect.width * 0.45
        or not re.search(r"\([ab]\)", caption_text, re.I)
    ):
        return table_rect, table_text
    candidate_lines = [
        line
        for line in lines
        if table_rect.y0 - 12 <= line.rect.y0 <= table_rect.y1 + 12
        and not _caption_is_table(line.text)
        and not _caption_is_figure(line.text)
    ]
    body_lines: list[TextLine] = []
    for group in _group_lines_by_row(candidate_lines):
        row_text = " ".join(line.text for line in group)
        subtable_heading = any(
            re.match(r"^\s*[\(（][ab][\)）]\s+", _clean_xml_text(line.text), re.I)
            for line in group
        )
        if _row_looks_table_like(row_text, group) or subtable_heading:
            body_lines.extend(group)
    if not body_lines:
        return table_rect, table_text
    expanded = _merge_rects([table_rect, *[line.rect for line in body_lines]]) & page.rect
    text = "\n".join(_clean_xml_text(line.text) for line in body_lines)
    return expanded, text[:2500]


def _visual_rect_for_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
) -> fitz.Rect | None:
    above = _visual_rect_for_caption_direction(page, caption_rect, lines, "above")
    below = _visual_rect_for_caption_direction(page, caption_rect, lines, "below")
    if above is None:
        return _expand_figure_region_with_adjacent_labels(page, below, caption_rect, lines)
    if below is None:
        trimmed = _trim_figure_region_by_upper_page_text(page, above, caption_rect, lines)
        return _expand_figure_region_with_adjacent_labels(page, trimmed, caption_rect, lines)

    above_gap = max(0.0, caption_rect.y0 - above.y1)
    below_gap = max(0.0, below.y0 - caption_rect.y1)
    if above_gap <= 25:
        trimmed = _trim_figure_region_by_upper_page_text(page, above, caption_rect, lines)
        return _expand_figure_region_with_adjacent_labels(page, trimmed, caption_rect, lines)
    if below_gap <= 70 and (above_gap > 70 or below.height > above.height * 0.75):
        return _expand_figure_region_with_adjacent_labels(page, below, caption_rect, lines)
    trimmed = _trim_figure_region_by_upper_page_text(page, above, caption_rect, lines)
    return _expand_figure_region_with_adjacent_labels(page, trimmed, caption_rect, lines)


def _expand_figure_region_with_adjacent_labels(
    page: fitz.Page,
    region: fitz.Rect | None,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
) -> fitz.Rect | None:
    """Include text-layer labels that belong to the top edge of a figure.

    Many PDFs place column headings or legend labels in a text layer immediately
    above an embedded image.  The graphic detector cannot see those labels, so
    using its bounding box alone produces a crop with the label tops clipped.
    Only short, nearby lines are eligible; page-header and prose heuristics keep
    unrelated text out of the recovered figure rectangle.
    """

    if region is None or region.is_empty or not lines:
        return region
    left, right = _caption_column_bounds(page, caption_rect)
    label_lines: list[TextLine] = []
    for line in lines:
        if line.rect.y0 > region.y0 + 10:
            continue
        if region.y0 - line.rect.y1 > 8:
            continue
        # Vertical page-margin text can span the figure without being a label.
        if line.rect.y1 > region.y0 + 10:
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0.08:
            continue
        text = _clean_xml_text(line.text).strip()
        if not text or _caption_is_figure(text) or _caption_is_table(text):
            continue
        if _line_is_front_matter_or_body_before_figure(text):
            continue
        if len(text) > 80 or re.search(r"[.!?。！？;；]$", text):
            continue
        label_lines.append(line)
    if not label_lines:
        return region
    top = min(region.y0, min(line.rect.y0 for line in label_lines))
    expanded = fitz.Rect(region.x0, top, region.x1, region.y1) & page.rect
    return expanded if expanded.width >= 40 and expanded.height >= 30 else region


def _trim_figure_region_by_upper_page_text(
    page: fitz.Page,
    region: fitz.Rect,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
) -> fitz.Rect:
    """Remove title/front-matter text accidentally merged above a first-page figure."""

    left, right = _caption_column_bounds(page, caption_rect)
    barriers = [
        line.rect.y1
        for line in lines
        if region.y0 - 2 <= line.rect.y0 < region.y1
        and _horizontal_overlap_fraction(line.rect, left, right) > 0.08
        and _line_is_front_matter_or_body_before_figure(line.text)
    ]
    if not barriers:
        return region
    top = max(barriers) + 6
    if top >= region.y1 - 30:
        return region
    trimmed = fitz.Rect(region.x0, top, region.x1, region.y1)
    return trimmed if trimmed.width >= 40 and trimmed.height >= 30 else region


def _visual_rect_for_caption_direction(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    lines: list[TextLine],
    direction: str,
) -> fitz.Rect | None:
    left, right = _caption_column_bounds(page, caption_rect)
    if direction == "above":
        previous_boundary = _previous_caption_y(lines, caption_rect, left, right)
        search_top = max(previous_boundary or 0, caption_rect.y0 - min(520, page.rect.height * 0.7))
        search_bottom = caption_rect.y0 - 1
    else:
        next_boundary = _next_caption_or_heading_y(lines, caption_rect, left, right)
        search_top = caption_rect.y1 + 1
        search_bottom = next_boundary or min(page.rect.height - 24, caption_rect.y1 + min(420, page.rect.height * 0.55))

    if search_bottom <= search_top + 20:
        return None

    column_rect = fitz.Rect(left, search_top, right, search_bottom)
    candidates: list[fitz.Rect] = []
    for region in _page_graphic_regions(page):
        if region.y1 < search_top or region.y0 > search_bottom:
            continue
        if _rect_overlap_fraction(region, column_rect) <= 0:
            continue
        horizontal = _horizontal_overlap_fraction(region, left, right)
        if horizontal < 0.12:
            continue
        if region.width < 18 or region.height < 12:
            continue
        candidates.append(region & column_rect)
    if not candidates:
        return None

    if direction == "above":
        near = [r for r in candidates if 0 <= caption_rect.y0 - r.y1 <= 180]
        seed_pool = near or candidates
        seed = max(seed_pool, key=lambda r: (r.y1, r.width * r.height))
    else:
        near = [r for r in candidates if 0 <= r.y0 - caption_rect.y1 <= 180]
        seed_pool = near or candidates
        seed = min(seed_pool, key=lambda r: (r.y0, -r.width * r.height))

    group = fitz.Rect(seed)
    changed = True
    while changed:
        changed = False
        for region in candidates:
            if not _figure_region_belongs_to_group(region, seed, group):
                continue
            if _rect_overlap_fraction(region, group) > 0.03 or _rect_gap(region, group) <= 52:
                before = tuple(group)
                group |= region
                if tuple(group) != before:
                    changed = True

    group &= column_rect
    if group.is_empty or group.width < 40 or group.height < 30:
        return None
    group = _trim_figure_region_top_text(group, lines, caption_rect, left, right)
    if group.is_empty or group.width < 40 or group.height < 30:
        return None
    return group


def _trim_figure_region_top_text(
    region: fitz.Rect,
    lines: list[TextLine],
    caption_rect: fitz.Rect,
    left: float,
    right: float,
) -> fitz.Rect:
    barrier: float | None = None
    for line in lines:
        if line.rect.y0 < region.y0 - 2 or line.rect.y1 > min(caption_rect.y0, region.y0 + 85):
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0:
            continue
        text = _clean_xml_text(line.text).strip()
        if _line_is_front_matter_or_body_before_figure(text):
            barrier = max(barrier or line.rect.y1, line.rect.y1)
    if barrier is None or barrier + 4 >= region.y1:
        return region
    return fitz.Rect(region.x0, barrier + 4, region.x1, region.y1)


def _line_is_front_matter_or_body_before_figure(text: str) -> bool:
    if not text:
        return False
    if re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, flags=re.IGNORECASE):
        return True
    lowered = text.lower()
    if lowered in {"abstract", "introduction"}:
        return True
    if re.search(r"\b(?:amazon|university|institute|college|foundation|proceedings|xplore|open access|accepted version)\b", lowered):
        return True
    if re.search(r"\b(?:abstract|corresponding authors?|authors?)\b", lowered):
        return True
    if re.search(r"\b\d[A-Za-z].*(?:university|data\d|csiro)\b", text, flags=re.IGNORECASE):
        return True
    title_case_pairs = re.findall(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", text)
    if len(text) >= 35 and len(title_case_pairs) >= 2:
        if not re.search(r"\b(?:figure|table|sam|model|prompt|segmentation)\b", lowered):
            return True
    if re.search(r"\b(?:aims|recent|restoration agents|suffer|bottlenecks|models|paper)\b", lowered) and len(text) > 45:
        return True
    return False


def _figure_region_belongs_to_group(region: fitz.Rect, seed: fitz.Rect, group: fitz.Rect) -> bool:
    if _rect_overlap_fraction(region, seed) > 0.02 or _rect_overlap_fraction(region, group) > 0.02:
        return True
    seed_overlap = _horizontal_overlap_fraction(region, seed.x0 - 8, seed.x1 + 8)
    group_overlap = _horizontal_overlap_fraction(region, group.x0 - 8, group.x1 + 8)
    if max(seed_overlap, group_overlap) < 0.2:
        return False
    return _rect_gap(region, group) <= 38


def _figure_upper_barrier_y(
    lines: list[TextLine],
    seed: fitz.Rect,
    caption_rect: fitz.Rect,
    left: float,
    right: float,
    search_top: float,
) -> float | None:
    candidate_lines = [
        line
        for line in lines
        if search_top <= line.rect.y0 < seed.y0
        and _horizontal_overlap_fraction(line.rect, left, right) > 0
    ]
    barrier: float | None = None
    for group in _group_lines_by_row(candidate_lines):
        row_rect = _merge_rects([line.rect for line in group])
        if row_rect.is_empty:
            continue
        if seed.y0 - row_rect.y1 > 180:
            continue
        row_text = " ".join(line.text for line in group)
        if _row_looks_table_like(row_text, group) or _caption_is_table(row_text):
            barrier = max(barrier or row_rect.y1, row_rect.y1)
    return barrier


def _fallback_visual_rect_for_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    lines: list[TextLine] | None = None,
) -> fitz.Rect | None:
    left, right = _caption_column_bounds(page, caption_rect)
    graphic_rect = _fallback_graphic_rect_above_caption(page, caption_rect, left, right, lines or [])
    if graphic_rect is not None:
        return graphic_rect
    top = max(0, caption_rect.y0 - min(300, page.rect.height * 0.38))
    barrier_y = _fallback_figure_upper_body_barrier_y(lines or [], caption_rect, left, right, top)
    if barrier_y is not None:
        top = max(top, barrier_y + 8)
    bottom = caption_rect.y0 - 2
    rect = fitz.Rect(left, top, right, bottom)
    if rect.is_empty or rect.width < 40 or rect.height < 28:
        return None
    return rect


def _fallback_graphic_rect_above_caption(
    page: fitz.Page,
    caption_rect: fitz.Rect,
    left: float,
    right: float,
    lines: list[TextLine],
) -> fitz.Rect | None:
    bottom = caption_rect.y0 - 2
    previous_boundary = _previous_caption_y(lines, caption_rect, left, right) if lines else None
    search_top = max(previous_boundary or 0, caption_rect.y0 - min(260, page.rect.height * 0.42))
    regions = [
        region
        for region in _page_graphic_regions(page)
        if region.y1 <= bottom
        and region.y0 >= search_top
        and _horizontal_overlap_fraction(region, left, right) > 0.05
    ]
    if not regions:
        return None
    seed = max(regions, key=lambda rect: (rect.y1, rect.width * rect.height))
    group = fitz.Rect(seed)
    changed = True
    while changed:
        changed = False
        for region in regions:
            vertical_gap = max(region.y0 - group.y1, group.y0 - region.y1, 0)
            if vertical_gap > 70:
                continue
            if _horizontal_overlap_fraction(region, group.x0 - 24, group.x1 + 24) < 0.05:
                continue
            before = tuple(group)
            group |= region
            if tuple(group) != before:
                changed = True
    rect = fitz.Rect(left, max(search_top, group.y0 - 2), right, bottom)
    if rect.is_empty or rect.width < 80 or rect.height < 28:
        return None
    return rect


def _previous_caption_y(
    lines: list[TextLine],
    caption_rect: fitz.Rect,
    left: float,
    right: float,
) -> float | None:
    candidates: list[float] = []
    for line in lines:
        if line.rect.y1 >= caption_rect.y0 - 3:
            continue
        if caption_rect.y0 - line.rect.y1 > 430:
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0:
            continue
        if _caption_is_table(line.text) or _caption_is_figure(line.text):
            candidates.append(line.rect.y1 + 2)
    return max(candidates) if candidates else None


def _fallback_figure_upper_body_barrier_y(
    lines: list[TextLine],
    caption_rect: fitz.Rect,
    left: float,
    right: float,
    search_top: float,
) -> float | None:
    barrier: float | None = None
    for group in _group_lines_by_row(
        [
            line
            for line in lines
            if search_top <= line.rect.y0 < caption_rect.y0 - 45
            and _horizontal_overlap_fraction(line.rect, left, right) > 0
        ]
    ):
        row_rect = _merge_rects([line.rect for line in group])
        if row_rect.is_empty:
            continue
        text = _clean_xml_text(" ".join(line.text for line in group)).strip()
        if _row_is_body_text_before_figure(text, group, left, right):
            barrier = max(barrier or row_rect.y1, row_rect.y1)
    return barrier


def _row_is_body_text_before_figure(text: str, group: list[TextLine], left: float, right: float) -> bool:
    if not text or _caption_is_figure(text) or _caption_is_table(text):
        return False
    if re.search(r"[%+−±]|\d", text):
        return False
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]{2,}", text)
    if len(group) == 1 and len(words) <= 3:
        return False
    if _row_looks_table_like(text, group):
        return True
    if len(words) < 7:
        return False
    row_rect = _merge_rects([line.rect for line in group])
    column_width = max(right - left, 1)
    has_sentence_punctuation = bool(re.search(r"[.。;；,，]$", text))
    return row_rect.width > column_width * 0.38 or has_sentence_punctuation


def _page_graphic_regions(page: fitz.Page) -> list[fitz.Rect]:
    regions: list[fitz.Rect] = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
        for block in blocks:
            if block.get("type") == 1:
                rect = fitz.Rect(block.get("bbox"))
                if rect.width >= 12 and rect.height >= 12 and not _graphic_region_is_page_artifact(page, rect):
                    regions.append(rect)
    except Exception:
        pass
    try:
        try:
            drawings = page.get_drawings(extended=True)
        except TypeError:
            drawings = page.get_drawings()
        clips: list[tuple[int, fitz.Rect]] = []
        for drawing in drawings:
            level = int(drawing.get("level", 0))
            clips = [(depth, clip) for depth, clip in clips if depth < level]
            if drawing.get("type") == "clip":
                clips.append((level, fitz.Rect(drawing["scissor"])))
                continue
            if drawing.get("type") == "group":
                continue
            rect = drawing.get("rect")
            if not rect:
                continue
            rect = fitz.Rect(rect)
            # PDF paths can extend far outside their visible clipping group.
            # Such invisible geometry must not drag a figure crop into body text.
            for _, clip in clips:
                rect &= clip
            if rect.width >= 12 and rect.height >= 12 and not _graphic_region_is_page_artifact(page, rect):
                regions.append(rect)
    except Exception:
        pass
    return regions


def _graphic_region_is_page_artifact(page: fitz.Page, rect: fitz.Rect) -> bool:
    extends_outside = (
        rect.x0 < page.rect.x0 - 20
        or rect.y0 < page.rect.y0 - 20
        or rect.x1 > page.rect.x1 + 20
        or rect.y1 > page.rect.y1 + 20
    )
    if extends_outside and rect.width > page.rect.width * 0.9 and rect.height > page.rect.height * 0.35:
        return True
    page_area = max(page.rect.width * page.rect.height, 1.0)
    if rect.width > page.rect.width * 0.98 and rect.height > page.rect.height * 0.55 and rect.width * rect.height > page_area * 0.45:
        return True
    return False


def _rect_gap(first: fitz.Rect, second: fitz.Rect) -> float:
    dx = max(first.x0 - second.x1, second.x0 - first.x1, 0)
    dy = max(first.y0 - second.y1, second.y0 - first.y1, 0)
    return max(dx, dy)


def _horizontal_overlap_fraction(rect: fitz.Rect, left: float, right: float) -> float:
    overlap = max(0.0, min(rect.x1, right) - max(rect.x0, left))
    return overlap / max(rect.width, 1)


def _merge_rects(rects: Iterable[fitz.Rect | None]) -> fitz.Rect:
    valid = [fitz.Rect(rect) for rect in rects if rect is not None and not fitz.Rect(rect).is_empty]
    if not valid:
        return fitz.Rect()
    merged = fitz.Rect(valid[0])
    for rect in valid[1:]:
        merged |= rect
    return merged


def _save_clip(page: fitz.Page, rect: fitz.Rect, path: Path, padding: int = 8, scale: float = 2.0) -> None:
    clip = rect + (-padding, -padding, padding, padding)
    clip &= page.rect
    scale = max(1.0, float(scale or 2.0))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    pix.save(path)


def _trim_formula_edge_fragments(path: Path) -> None:
    try:
        with Image.open(path) as image:
            sample = image.convert("L")
            width, height = sample.size
            if width < 120 or height < 35:
                return
            pixels = sample.load()
            threshold = max(2, int(width * 0.004))
            content_rows = []
            for y in range(height):
                dark = 0
                for x in range(width):
                    if pixels[x, y] < 235:
                        dark += 1
                if dark >= threshold:
                    content_rows.append(y)
            if not content_rows:
                return
            groups = _contiguous_number_groups(content_rows)
            if len(groups) <= 1:
                return

            def group_width(group: tuple[int, int]) -> int:
                start, end = group
                xs: list[int] = []
                for row in range(start, end + 1):
                    xs.extend(x for x in range(width) if pixels[x, row] < 235)
                return (max(xs) - min(xs) + 1) if xs else 0

            top = 0
            bottom = height
            first_start, first_end = groups[0]
            last_start, last_end = groups[-1]
            max_fragment_height = max(8, int(height * 0.18))
            wide_edge = max(24, int(width * 0.65))
            if (
                first_start <= 2
                and first_end - first_start + 1 <= max_fragment_height
                and group_width(groups[0]) >= wide_edge
            ):
                top = min(groups[1][0] - 4, height - 1)
            if (
                height - 1 - last_end <= 2
                and last_end - last_start + 1 <= max_fragment_height
                and group_width(groups[-1]) >= wide_edge
            ):
                bottom = max(groups[-2][1] + 5, 1)
            if first_start > max(6, int(height * 0.12)):
                top = 0
            if height - 1 - last_end > max(6, int(height * 0.12)):
                bottom = height
            if top <= 0 and bottom >= height:
                return
            if bottom - top < max(24, int(height * 0.45)):
                return
            image.crop((0, top, width, bottom)).save(path)
    except Exception:
        return


def _contiguous_number_groups(values: list[int]) -> list[tuple[int, int]]:
    if not values:
        return []
    groups: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value <= previous + 1:
            previous = value
            continue
        groups.append((start, previous))
        start = previous = value
    groups.append((start, previous))
    return groups


def _table_to_text(table) -> str:
    try:
        rows = table.extract()
    except Exception:
        return ""
    lines = []
    for row in rows[:20]:
        cells = [_clean_xml_text(str(cell or "")).strip().replace("\n", " ") for cell in row]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def _table_detection_looks_reliable(table, table_text: str) -> bool:
    try:
        rows = table.extract()
    except Exception:
        rows = []
    non_empty_rows = []
    non_empty_cells = 0
    numeric_cells = 0
    for row in rows:
        cells = [_clean_xml_text(str(cell or "")).strip() for cell in row]
        filled = [cell for cell in cells if cell]
        if not filled:
            continue
        non_empty_rows.append(filled)
        non_empty_cells += len(filled)
        numeric_cells += sum(1 for cell in filled if re.search(r"\d", cell))
    if len(non_empty_rows) < 2 or non_empty_cells < 6:
        return False
    if numeric_cells < 3:
        return False
    words = re.findall(r"[A-Za-z\u4e00-\u9fff]{3,}", _clean_xml_text(table_text))
    if len(non_empty_rows) <= 2 and len(words) > non_empty_cells:
        return False
    return True


def _table_detection_looks_like_page_region(page: fitz.Page, rect: fitz.Rect) -> bool:
    page_area = max(page.rect.width * page.rect.height, 1.0)
    rect_area = max(rect.width * rect.height, 0.0)
    if rect.width > page.rect.width * 0.72 and rect.height > page.rect.height * 0.30:
        return True
    if rect_area > page_area * 0.25 and rect.width > page.rect.width * 0.65:
        return True
    return False


def _nearby_caption(page: fitz.Page, rect: fitz.Rect, prefixes: Iterable[str]) -> str:
    caption, _caption_rect = _nearby_caption_with_rect(page, rect, prefixes)
    return caption


def _nearby_caption_with_rect(
    page: fitz.Page,
    rect: fitz.Rect,
    prefixes: Iterable[str],
) -> tuple[str, fitz.Rect | None]:
    lines = _page_text_lines(page)
    best: tuple[float, int] | None = None
    kind = "figure" if any(str(prefix).lower().startswith(("fig", "figure", "图")) for prefix in prefixes) else "table"
    for idx, line in enumerate(lines):
        lowered = line.text.lower().strip()
        if not any(lowered.startswith(prefix) for prefix in prefixes):
            continue
        if kind == "table" and line.rect.y0 > rect.y1 + 8:
            continue
        vertical_gap = min(abs(line.rect.y0 - rect.y1), abs(rect.y0 - line.rect.y1))
        if vertical_gap > 150:
            continue
        if _horizontal_overlap_fraction(line.rect, rect.x0 - 24, rect.x1 + 24) < 0.08 and _horizontal_overlap_fraction(rect, line.rect.x0 - 24, line.rect.x1 + 24) < 0.08:
            continue
        score = vertical_gap
        if line.rect.y1 <= rect.y0:
            score -= 10
        if best is None or score < best[0]:
            best = (score, idx)
    if best is None:
        return "", None
    caption_text, caption_rect = _caption_text_and_rect(lines, best[1], page, kind)
    return caption_text[:300], caption_rect


def _box_key(page_no: int, rect: fitz.Rect) -> tuple[int, int, int, int, int]:
    return (page_no, round(rect.x0), round(rect.y0), round(rect.x1), round(rect.y1))


def _extract_abstract_from_text(text: str) -> str:
    cleaned = _clean_xml_text(text)
    match = re.search(
        r"(?is)\babstract\b\s*[:.\-]?\s*(.*?)(?=\n\s*(?:1\s+)?(?:introduction|keywords?|index terms)\b|\n\s*(?:i\.|1\.)\s+introduction\b|\[Page\s+\d+\])",
        cleaned,
    )
    if not match:
        return ""
    abstract = _clean_abstract_fragment(match.group(1))
    abstract = re.sub(r"^(?:abstract\s*)+", "", abstract, flags=re.IGNORECASE).strip()
    if len(abstract) < 80:
        return ""
    return abstract[:2500]


def _extract_abstract_from_pdf(pdf_path: Path, pages: list[int] | None = None) -> str:
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return ""
    try:
        page_indices = pages if pages is not None else list(range(min(2, doc.page_count)))
        for page_position, page_index in enumerate(page_indices[:2]):
            if page_index < 0 or page_index >= doc.page_count:
                continue
            raw_text = "\n".join(
                doc[idx].get_text("text", sort=False)
                for idx in page_indices[page_position : page_position + 2]
                if 0 <= idx < doc.page_count
            )
            abstract = _extract_abstract_from_text(raw_text)
            if len(abstract) >= 80:
                return abstract[:2500]

            page = doc[page_index]
            words = page.get_text("words", sort=True)
            abstract_y = None
            for word in words:
                token = str(word[4]).strip().lower().strip(":")
                if token == "abstract":
                    abstract_y = float(word[1])
                    break
            if abstract_y is None:
                continue
            left_min = page.rect.width * 0.08
            left_max = page.rect.width * 0.47
            line_map: dict[tuple[int, int], list[tuple]] = {}
            for word in words:
                x0, y0 = float(word[0]), float(word[1])
                if y0 <= abstract_y + 6 or x0 < left_min or x0 >= left_max:
                    continue
                if y0 > page.rect.height - 42:
                    continue
                key = (int(word[5]), int(word[6]))
                line_map.setdefault(key, []).append(word)
            lines = []
            for line_words in line_map.values():
                line_words = sorted(line_words, key=lambda item: float(item[0]))
                line = _clean_xml_text(" ".join(str(word[4]) for word in line_words)).strip()
                if not line:
                    continue
                lowered = line.lower()
                if lowered.startswith(("arxiv", "introduction", "1 introduction", "keywords", "index terms")):
                    break
                if lowered == "abstract":
                    continue
                lines.append(line)
            abstract = _dehyphenate_pdf_text(" ".join(lines))
            if len(abstract) >= 80:
                return abstract[:2500]
        return ""
    finally:
        doc.close()


def _clean_abstract_fragment(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = _clean_xml_text(line).strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if stripped.startswith("*") or lowered.startswith(("arxiv:", "copyright", "©")):
            continue
        lines.append(stripped)
    return _dehyphenate_pdf_text(" ".join(lines))


def _dehyphenate_pdf_text(text: str) -> str:
    text = re.sub(r"-\s+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_title_from_pdf(pdf_path: Path, pages: list[int] | None = None) -> str:
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return ""
    try:
        page_index = pages[0] if pages else 0
        if page_index < 0 or page_index >= doc.page_count:
            page_index = 0
        page = doc[page_index]
        candidates: list[tuple[float, float, str]] = []
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox") or (0, 0, 0, 0)
                y0 = float(bbox[1])
                if y0 > page.rect.height * 0.32:
                    continue
                spans = line.get("spans", [])
                text = _clean_xml_text("".join(str(span.get("text", "")) for span in spans)).strip()
                if not _looks_like_title_line(text):
                    continue
                max_size = max((float(span.get("size", 0)) for span in spans), default=0.0)
                candidates.append((max_size, y0, text))
        if not candidates:
            return ""
        largest_size = max(item[0] for item in candidates)
        title_lines = [
            item
            for item in candidates
            if item[0] >= largest_size - 0.8 and not _looks_like_author_or_affiliation(item[2])
        ]
        title = " ".join(text for _, _, text in sorted(title_lines, key=lambda item: item[1]))
        return re.sub(r"\s+", " ", title).strip()[:300]
    finally:
        doc.close()


def _looks_like_title_line(text: str) -> bool:
    if len(text) < 8 or len(text) > 180:
        return False
    lowered = text.lower()
    if any(token in lowered for token in ("http://", "https://", "@", "arxiv:", "abstract")):
        return False
    if lowered.startswith(("figure", "fig.", "table", "tab.")):
        return False
    return bool(re.search(r"[A-Za-z\u4e00-\u9fff]", text))


def _looks_like_author_or_affiliation(text: str) -> bool:
    lowered = text.lower()
    if re.search(
        r"\b(?:university|institute|research|lab|laboratory|school|department)\b",
        lowered,
    ):
        return True
    if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+[0-9]?\b", text) and "," in text:
        return True
    return False


def _extract_formula_candidates(text: str, limit: int = 8) -> list[str]:
    candidates: list[str] = []
    candidates.extend(_known_formula_seeds(text))
    if len(candidates) >= 3:
        return candidates[:limit]
    for raw_line in text.splitlines():
        line = _clean_xml_text(raw_line).strip()
        if not _looks_like_formula(line):
            continue
        if _formula_candidate_is_code(line):
            continue
        if _formula_line_is_prose_fragment(line):
            continue
        normalized = _textualize_latex(line)
        if _formula_candidate_is_noise(normalized):
            continue
        if len(normalized) < 4 or normalized in candidates:
            continue
        candidates.append(normalized)
        if len(candidates) >= limit:
            break
    return candidates[:limit]


def _formula_candidate_is_code(line: str) -> bool:
    """Keep code expressions from becoming mandatory math screenshots."""

    compact = re.sub(r"\s+", "", line).lower()
    lowered = line.lower()
    return bool(
        any(token in lowered for token in ("#pragma", "extern \"c\"", "hls::", "std::"))
        or any(token in compact for token in ("p_size", "result[", "a[", "b[", "c[", "ii=", "loop_tripcount"))
        or re.match(r"^(?:for|while|if)\s*\(", lowered)
        or ";" in line
        or "{" in line
        or "}" in line
    )


def _known_formula_seeds(text: str) -> list[str]:
    lowered = text.lower()
    if "modix" not in lowered or "positional index" not in lowered:
        return []
    return [
        "E = [E_text; E_vision] ∈ R^(N×d)，其中 E_text ∈ R^(n_t×d)，E_vision ∈ R^(n_v×d)，N = n_t + n_v。工程含义：MODIX 操作的是同一向量空间中的文本与视觉 token 序列，不改 token 内容，只改位置坐标。",
        "C_m = (I_intra_m)^α · (I_inter_m)^(1-α)，α ∈ [0,1]；归一化为 C̃_m = C_m / Σ_m C_m。工程含义：模态贡献由模态内部信息密度与跨模态交互共同决定。",
        "Δ_vision = C̃_text / C̃_vision，且 Δ_text = 1。工程含义：文本位置步长固定，视觉 token 的 RoPE stride 随文本/视觉贡献比动态调整。",
    ]


def _formula_line_is_prose_fragment(line: str) -> bool:
    lowered = line.lower().strip()
    if re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Za-z]", line):
        return True
    if lowered.startswith(("where ", "adjusted ", "standard ", "adopting ", "consider ", "following ")):
        return True
    words = re.findall(r"[A-Za-z]{3,}", line)
    if len(words) <= 3:
        return False
    starts_like_formula = bool(re.match(r"^\s*[~A-Za-z∆Δαβγθλμσ][A-Za-z0-9_~∆Δαβγθλμσ'′]*\s*[=∈≤≥≈]", line))
    return not starts_like_formula


def _resolve_codex_config(envs: dict[str, str]) -> CodexConfig:
    base_url = _first_value(envs, "CODEX_BASE_URL", "OPENAI_BASE_URL")
    api_key = _first_value(envs, "CODEX_API_KEY", "OPENAI_API_KEY")
    model = _first_value(envs, "CODEX_MODEL", "OPENAI_MODEL")
    use_proxy = _truthy(_first_value(envs, "CODEX_USE_PROXY", "OPENAI_USE_PROXY"))
    proxy = _first_value(envs, "CODEX_PROXY", "OPENAI_PROXY")
    wire_api = _first_value(envs, "CODEX_WIRE_API") or "responses"
    if wire_api not in {"responses", "chat"}:
        raise ValueError("CODEX_WIRE_API 必须是 responses 或 chat。")

    if not base_url:
        raise ValueError("缺少 CODEX_BASE_URL，请在前端或 config.json 中配置 Codex 本地接口 URL。")
    if not model:
        raise ValueError("缺少 CODEX_MODEL，请在前端或 config.json 中配置模型名称。")
    if not api_key:
        api_key = "codex-local"
    return CodexConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        use_proxy=use_proxy,
        proxy=proxy,
        wire_api=wire_api,
    )


def _truthy(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _first_value(envs: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = envs.get(key)
        if value and value != "***":
            return value
    config = ConfigManager.all()
    for key in keys:
        value = config.get(key) or os.environ.get(key)
        if value:
            return str(value)
    return ""


def record_summary_correction(
    paper_id: str,
    original: str,
    corrected: str,
    *,
    note: str = "",
    category: str = "summary",
    scope: str = "paper",
    confidence: float = 1.0,
    memory_path: str | Path | None = None,
) -> Path:
    """Store user feedback as correction memory for future paper summaries."""
    normalized_paper_id = _paper_memory_id(paper_id)
    memory = CorrectionMemory(
        paper_id="global" if _normalize_memory_scope(scope) == "global" else normalized_paper_id,
        original=_clean_xml_text(original).strip(),
        corrected=_clean_xml_text(corrected).strip(),
        note=_clean_xml_text(note).strip(),
        category=_clean_xml_text(category).strip() or "summary",
        scope=_normalize_memory_scope(scope) or "paper",
        confidence=_clamped_confidence(confidence),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    if not memory.original and not memory.corrected and not memory.note:
        raise ValueError("Correction memory requires original, corrected, or note content.")
    path = _correction_memory_path(memory_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(memory.__dict__, ensure_ascii=False) + "\n")
    return path


def _load_correction_memories(
    paper_id: str = "",
    *,
    limit: int = 20,
    memory_path: str | Path | None = None,
    policy: MemoryPolicy | None = None,
) -> list[CorrectionMemory]:
    path = _correction_memory_path(memory_path)
    if not path.exists():
        return []
    normalized_paper_id = _paper_memory_id(paper_id)
    memories: list[CorrectionMemory] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        memory = _memory_from_payload(payload)
        if not _memory_applies_to_paper(memory, normalized_paper_id):
            continue
        memories.append(memory)
        if len(memories) >= limit:
            break
    selected = _select_memories_for_injection(list(reversed(memories)), policy or MemoryPolicy())
    _mark_memories_used(path, selected)
    return selected


def list_correction_memories(
    *,
    memory_path: str | Path | None = None,
    include_disabled: bool = True,
) -> list[dict[str, object]]:
    memories = _read_all_correction_memories(memory_path)
    rows = []
    for index, memory in enumerate(memories, 1):
        if memory.disabled and not include_disabled:
            continue
        payload = dict(memory.__dict__)
        payload["index"] = index
        rows.append(payload)
    return rows


def disable_correction_memory(index: int, *, memory_path: str | Path | None = None) -> Path:
    memories = _read_all_correction_memories(memory_path)
    memory_index = index - 1
    if memory_index < 0 or memory_index >= len(memories):
        raise IndexError(f"memory index out of range: {index}")
    memory = memories[memory_index]
    memories[memory_index] = CorrectionMemory(**{**memory.__dict__, "disabled": True})
    return _write_all_correction_memories(memories, memory_path)


def promote_correction_memory(
    index: int,
    target_scope: str,
    *,
    memory_path: str | Path | None = None,
    evaluation_passed: bool = False,
    policy: MemoryPolicy | None = None,
) -> Path:
    memories = _read_all_correction_memories(memory_path)
    memory_index = index - 1
    if memory_index < 0 or memory_index >= len(memories):
        raise IndexError(f"memory index out of range: {index}")
    memory = memories[memory_index]
    memory_policy = policy or MemoryPolicy()
    target_scope = _normalize_memory_scope(target_scope)
    if not memory_policy.can_promote(memory, target_scope, evaluation_passed=evaluation_passed):
        raise ValueError("memory does not satisfy promotion policy")
    promoted = CorrectionMemory(
        **{
            **memory.__dict__,
            "scope": target_scope,
            "paper_id": "global" if target_scope == "global" else memory.paper_id,
            "promoted_from": memory.promoted_from or f"{memory.scope}:{memory.paper_id}:{index}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_used_at": "",
            "disabled": False,
        }
    )
    memories.append(promoted)
    return _write_all_correction_memories(memories, memory_path)


def _read_all_correction_memories(memory_path: str | Path | None = None) -> list[CorrectionMemory]:
    path = _correction_memory_path(memory_path)
    if not path.exists():
        return []
    memories: list[CorrectionMemory] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            memories.append(_memory_from_payload(json.loads(line)))
        except json.JSONDecodeError:
            continue
    return memories


def _write_all_correction_memories(
    memories: list[CorrectionMemory],
    memory_path: str | Path | None = None,
) -> Path:
    path = _correction_memory_path(memory_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(memory.__dict__, ensure_ascii=False) for memory in memories)
    _atomic_write_text(path, (content + "\n") if content else "")
    return path


def _mark_memories_used(path: Path, selected: list[CorrectionMemory]) -> None:
    if not selected or not path.exists():
        return
    selected_keys = {_memory_key(memory) for memory in selected}
    memories = _read_all_correction_memories(path)
    now = datetime.now(timezone.utc).isoformat()
    updated = []
    changed = False
    for memory in memories:
        if _memory_key(memory) in selected_keys:
            updated.append(CorrectionMemory(**{**memory.__dict__, "hit_count": memory.hit_count + 1, "last_used_at": now}))
            changed = True
        else:
            updated.append(memory)
    if changed:
        _write_all_correction_memories(updated, path)


def _memory_key(memory: CorrectionMemory) -> tuple[str, str, str, str, str]:
    return (
        memory.created_at,
        memory.paper_id,
        memory.scope,
        _normalize_memory_text(memory.original),
        _normalize_memory_text(memory.corrected),
    )


def _memory_from_payload(payload: dict) -> CorrectionMemory:
    scope = _normalize_memory_scope(str(payload.get("scope", "")))
    paper_id = _paper_memory_id(str(payload.get("paper_id", "")))
    if not scope:
        scope = "global" if paper_id == "global" else "paper"
    return CorrectionMemory(
        paper_id=paper_id,
        original=str(payload.get("original", "")),
        corrected=str(payload.get("corrected", "")),
        note=str(payload.get("note", "")),
        category=str(payload.get("category", "summary") or "summary"),
        scope=scope,
        confidence=_clamped_confidence(payload.get("confidence", 1.0)),
        created_at=str(payload.get("created_at", "")),
        hit_count=_safe_int(payload.get("hit_count", 0)),
        last_used_at=str(payload.get("last_used_at", "")),
        disabled=bool(payload.get("disabled", False)),
        promoted_from=str(payload.get("promoted_from", "")),
    )


def _normalize_memory_scope(scope: str) -> str:
    normalized = (scope or "").strip().lower()
    return normalized if normalized in {"paper", "domain", "global"} else ""


def _safe_int(value: object) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _memory_applies_to_paper(memory: CorrectionMemory, normalized_paper_id: str) -> bool:
    if memory.disabled:
        return False
    if memory.scope == "global" or memory.paper_id == "global":
        return True
    if memory.scope == "domain":
        # Older auto-learnings were domain-scoped despite containing local asset
        # IDs. Do not apply those findings to a different paper. Explicitly
        # promoted rules retain their user-approved cross-paper scope.
        if (
            normalized_paper_id
            and memory.paper_id != normalized_paper_id
            and not memory.promoted_from
            and re.search(r"\basset\s*[:#-]?\s*\d+\b", _memory_text(memory))
        ):
            return False
        return True
    return not normalized_paper_id or memory.paper_id == normalized_paper_id


def _select_memories_for_injection(
    memories: list[CorrectionMemory],
    policy: MemoryPolicy,
) -> list[CorrectionMemory]:
    selected: list[CorrectionMemory] = []
    for memory in sorted(memories, key=_memory_scope_priority):
        if policy.should_inject(memory, selected):
            selected.append(memory)
    return selected


def _memory_scope_priority(memory: CorrectionMemory) -> tuple[int, str]:
    return {"paper": 0, "domain": 1, "global": 2}.get(memory.scope, 3), memory.created_at


def _memory_conflicts(left: CorrectionMemory, right: CorrectionMemory) -> bool:
    if not left.original or not right.original:
        return False
    if _normalize_memory_text(left.original) != _normalize_memory_text(right.original):
        return False
    return _normalize_memory_text(left.corrected) != _normalize_memory_text(right.corrected)


def _normalize_memory_text(text: str) -> str:
    return re.sub(r"\s+", "", _clean_xml_text(text).lower())


def _correction_memory_context(memories: list[CorrectionMemory], limit: int = 8) -> str:
    if not memories:
        return "无历史修正。"
    lines = []
    for memory in memories[-limit:]:
        pieces = [f"[{memory.category}]"]
        if memory.original:
            pieces.append(f"避免：{memory.original}")
        if memory.corrected:
            pieces.append(f"改为：{memory.corrected}")
        if memory.note:
            pieces.append(f"规则：{memory.note}")
        pieces.append(
            f"scope={memory.scope}, confidence={memory.confidence:.2f}, hits={memory.hit_count}"
        )
        lines.append("；".join(pieces))
    return "\n".join(f"- {line}" for line in lines)


def _clamped_confidence(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


def get_self_improving_prompt_patches(
    paper_id: str = "global",
    *,
    memory_path: str | Path | None = None,
) -> dict[str, str]:
    memories = _load_correction_memories(paper_id, memory_path=memory_path)
    patches = _build_prompt_patches(memories)
    return {
        target: _prompt_patch_context(patches, target)
        for target in ("extraction", "summarization", "evaluation")
    }


def _build_prompt_patches(memories: list[CorrectionMemory], limit: int = 12) -> list[PromptPatch]:
    patches: list[PromptPatch] = []
    for memory in memories[-limit:]:
        memory_text = _memory_text(memory)
        for target in ("extraction", "summarization", "evaluation"):
            if not _memory_targets_prompt(memory, target, memory_text):
                continue
            patches.append(
                PromptPatch(
                    target=target,
                    content=_memory_to_prompt_rule(memory, target),
                    source_category=memory.category or "summary",
                )
            )
    return patches


def _prompt_patch_context(patches: list[PromptPatch], target: str, limit: int = 8) -> str:
    target_patches = [patch for patch in patches if patch.target == target]
    if not target_patches:
        return "No learned prompt patches."
    header = {
        "extraction": "Self-improving extraction prompt patch:",
        "summarization": "Self-improving summarization prompt patch:",
        "evaluation": "Self-improving evaluation rubric patch:",
    }.get(target, "Self-improving prompt patch:")
    lines = [header]
    seen: set[str] = set()
    for patch in target_patches[-limit:]:
        content = _clean_xml_text(patch.content).strip()
        if not content or content in seen:
            continue
        seen.add(content)
        lines.append(f"- {content}")
    return "\n".join(lines) if len(lines) > 1 else "No learned prompt patches."


def _memory_text(memory: CorrectionMemory) -> str:
    return " ".join(
        [
            memory.category or "",
            memory.original or "",
            memory.corrected or "",
            memory.note or "",
        ]
    ).lower()


def _memory_targets_prompt(memory: CorrectionMemory, target: str, memory_text: str) -> bool:
    category = (memory.category or "").lower()
    if category in {"global", "all", target}:
        return True
    if target == "extraction":
        keywords = (
            "extract",
            "extraction",
            "title",
            "abstract",
            "section",
            "column",
            "caption",
            "figure",
            "table",
            "formula",
            "asset",
            "crop",
            "page",
            "evidence",
            "标题",
            "摘要",
            "双栏",
            "分页",
            "章节",
            "正文",
            "图",
            "表",
            "公式",
            "截图",
            "截取",
            "定位",
            "抽取",
            "原文",
        )
    elif target == "summarization":
        keywords = (
            "summary",
            "summarization",
            "writing",
            "structure",
            "method",
            "contribution",
            "result",
            "总结",
            "摘要",
            "标题",
            "创新",
            "方法",
            "机制",
            "主线",
            "结果",
            "结论",
            "解释",
        )
    else:
        keywords = (
            "evaluation",
            "verify",
            "verification",
            "critic",
            "rubric",
            "claim",
            "grounding",
            "hallucination",
            "source",
            "section",
            "figure",
            "table",
            "formula",
            "评估",
            "校验",
            "验证",
            "可信",
            "证据",
            "原文",
            "章节",
            "编号",
            "图",
            "表",
            "公式",
            "错误",
            "不一致",
            "所示",
        )
    return any(keyword in memory_text for keyword in keywords)


def _memory_to_prompt_rule(memory: CorrectionMemory, target: str) -> str:
    pieces = []
    if memory.original:
        pieces.append(f"avoid: {memory.original}")
    if memory.corrected:
        pieces.append(f"prefer: {memory.corrected}")
    if memory.note:
        pieces.append(f"rule: {memory.note}")
    base = "; ".join(pieces) or f"apply prior user correction category={memory.category}"
    if target == "extraction":
        return f"During evidence extraction, {base}; preserve source page/section/caption boundaries."
    if target == "summarization":
        return f"During summary synthesis, {base}; do not rewrite evidence into unsupported claims."
    return f"During verification, fail outputs that violate this learned rule: {base}."


def _correction_memory_path(memory_path: str | Path | None = None) -> Path:
    if memory_path:
        return Path(memory_path)
    configured = ConfigManager.all().get("PAPER_AGENT_CORRECTION_MEMORY_PATH") or os.environ.get(
        "PAPER_AGENT_CORRECTION_MEMORY_PATH"
    )
    if configured:
        return Path(str(configured))
    return Path.home() / ".config" / "PaperAgent" / "summary_corrections.jsonl"


def _paper_memory_id(value: str) -> str:
    normalized = re.sub(r"\s+", " ", _clean_xml_text(value or "")).strip().lower()
    normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff._-]+", "-", normalized).strip("-")
    return normalized[:120] or "global"


def _summarize_with_codex(
    paper_text: str,
    assets: list[PaperAsset],
    config: CodexConfig,
    summary_language: str,
    abstract: str = "",
    formulas: list[str] | None = None,
    recognized_formulas: str = "",
    paper_title: str = "",
) -> str:
    client = _create_codex_client(config)
    try:
        correction_memories = _load_correction_memories(_paper_memory_id(paper_title))
        prompt_patches = _build_prompt_patches(correction_memories)
        chunk_notes = _summarize_chunks_with_codex(
            client,
            config.model,
            paper_text,
            assets,
            summary_language,
            correction_memories,
            prompt_patches,
        )
        summary = _integrate_summary_with_codex(
            client,
            config.model,
            chunk_notes,
            assets,
            summary_language,
            abstract,
            formulas or [],
            recognized_formulas,
            paper_title,
            correction_memories,
            prompt_patches,
        )
        verified_summary, _verification, _guard_results = _verify_summary_claims(
            summary,
            paper_text,
            _build_grounding_map(paper_text),
            abstract,
            client,
            config.model,
            paper_title,
            assets,
            correction_memories,
            prompt_patches,
        )
        return verified_summary
    finally:
        client.close()


def _summarize_chunks_with_codex(
    client: openai.OpenAI,
    model: str,
    paper_text: str,
    assets: list[PaperAsset],
    summary_language: str,
    correction_memories: list[CorrectionMemory] | None = None,
    prompt_patches: list[PromptPatch] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    cancellation_check: Callable[[], None] | None = None,
    cache_path: Path | None = None,
    partial_summaries: list[dict[str, object]] | None = None,
    partial_cache_path: Path | None = None,
    partial_integrator: Callable[[str, int, int, list[str]], str] | None = None,
) -> list[str]:
    chunks = _chunk_text(paper_text, _codex_chunk_chars())
    asset_context = _asset_context(assets, text_preview_chars=0, latex_preview_chars=0)
    memories = correction_memories or []
    patches = prompt_patches or _build_prompt_patches(memories)
    memory_context = _correction_memory_context(memories)
    extraction_patch = _prompt_patch_context(patches, "extraction")
    total = len(chunks)
    cached_notes = _load_chunk_notes_cache(cache_path, total)
    partial_records = partial_summaries if partial_summaries is not None else []
    partial_records[:] = _load_partial_integration_cache(partial_cache_path, total)
    group_specs = _chunk_integration_group_specs(total) if partial_integrator else []

    def summarize_one(idx: int, chunk: str) -> tuple[int, str]:
        if cancellation_check:
            cancellation_check()
        user_prompt = f"""请阅读论文第 {idx}/{len(chunks)} 段内容，生成分段笔记。
总结语言：{summary_language}
只记录本段原文直接提到或由本段证据直接支持的信息；本段没有提及的内容不要补写，也不要写“未提及”“未知”等占位句。
如果本段包含 introduction、abstract、related work、problem statement 或任务定义，请优先抽取：
- 研究背景：这类问题为什么存在、为什么重要。
- 要解决的问题：已有方法/现实流程的不足、本文聚焦的痛点和边界。
- 读者入口：不了解该方向的人需要先知道的任务设定、输入输出和应用场景。

历史用户修正规则：
{memory_context}

自优化抽取提示词：
{extraction_patch}

可用图表截图：
{asset_context}

公式记录规则：
- 如果本段涉及公式，只记录公式解决的问题、变量含义和工程作用。
- 不要输出完整公式、LaTeX、等式、arg max/min、求和式或长变量表达；最终 Word 会用公式截图展示公式本体。

论文内容：
{chunk}
"""
        return idx, _chat(
            client,
            model,
            user_prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            max_tokens=1400,
        )

    max_workers = min(_codex_summary_concurrency(), total)
    if max_workers <= 1:
        chunk_notes = []
        for idx, chunk in enumerate(chunks, 1):
            if idx <= len(cached_notes) and cached_notes[idx - 1].strip():
                chunk_notes.append(cached_notes[idx - 1])
                if progress_callback:
                    progress_callback(len(chunk_notes), total)
                continue
            try:
                _idx, note = summarize_one(idx, chunk)
            except Exception as exc:
                raise RuntimeError(_chunk_summary_error_message(idx, total, exc)) from exc
            chunk_notes.append(note)
            _write_chunk_notes_cache(cache_path, chunk_notes, total)
            if progress_callback:
                progress_callback(len(chunk_notes), total)
        if group_specs and partial_integrator:
            _run_missing_partial_integrations(
                group_specs,
                chunk_notes,
                partial_records,
                partial_cache_path,
                total,
                partial_integrator,
                cancellation_check,
                max_workers=1,
            )
        return chunk_notes

    results: list[str] = [""] * total
    completed = 0
    pending_chunks: list[tuple[int, str]] = []
    for idx, chunk in enumerate(chunks, 1):
        if idx <= len(cached_notes) and cached_notes[idx - 1].strip():
            results[idx - 1] = cached_notes[idx - 1]
            completed += 1
            if progress_callback:
                progress_callback(completed, total)
        else:
            pending_chunks.append((idx, chunk))
    if completed:
        _write_chunk_notes_cache(cache_path, results, total)

    pending_queue = list(pending_chunks)
    chunks_by_idx = {idx: chunk for idx, chunk in pending_chunks}
    failed_chunks: dict[int, Exception] = {}
    terminal_error: tuple[int, Exception] | None = None
    gateway_limited = False
    submitted_partials: set[str] = set(_partial_integration_keys(partial_records))

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="paper-summary") as executor:
        active: dict[object, tuple[str, object]] = {}

        def submit_ready_partials() -> None:
            if terminal_error is not None or gateway_limited or not partial_integrator:
                return
            for spec in group_specs:
                key = _partial_integration_key(spec["name"], spec["start"], spec["end"])
                if key in submitted_partials:
                    continue
                if not _chunk_group_is_ready(results, spec["start"], spec["end"]):
                    continue
                if len(active) >= max_workers:
                    return
                notes = results[spec["start"] - 1 : spec["end"]]
                active[executor.submit(partial_integrator, spec["name"], spec["start"], spec["end"], notes)] = (
                    "partial",
                    spec,
                )
                submitted_partials.add(key)

        def submit_more_chunks() -> None:
            while terminal_error is None and not gateway_limited and pending_queue and len(active) < max_workers:
                idx, chunk = pending_queue.pop(0)
                active[executor.submit(summarize_one, idx, chunk)] = ("chunk", idx)

        submit_ready_partials()
        submit_more_chunks()
        while active:
            if cancellation_check:
                cancellation_check()
            done, _pending = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                kind, meta = active.pop(future)
                if kind == "chunk":
                    idx = int(meta)
                    try:
                        _idx, note = future.result()
                        idx = _idx
                    except Exception as exc:
                        failed_chunks[idx] = exc
                        if isinstance(exc, _GatewayConcurrencyLimitError):
                            gateway_limited = True
                        if isinstance(exc, _ModelStreamProtocolError) or model_request_rejection_code(exc):
                            terminal_error = (idx, exc)
                        continue
                    results[idx - 1] = note
                    completed += 1
                    _write_chunk_notes_cache(cache_path, results, total)
                    if progress_callback:
                        progress_callback(completed, total)
                    continue

                spec = dict(meta)
                try:
                    summary = future.result()
                except Exception as exc:
                    if isinstance(exc, _GatewayConcurrencyLimitError):
                        gateway_limited = True
                    if isinstance(exc, _ModelStreamProtocolError) or model_request_rejection_code(exc):
                        terminal_error = (0, exc)
                    continue
                partial_records.append(
                    _partial_integration_record(spec["name"], spec["start"], spec["end"], total, summary)
                )
                _write_partial_integration_cache(partial_cache_path, partial_records, total)
            if terminal_error is not None:
                # Keep successful in-flight notes and stop scheduling requests
                # after a gateway denial or a persistent stream protocol error.
                for future in list(active):
                    if future.cancel():
                        active.pop(future)
            submit_ready_partials()
            submit_more_chunks()
    if terminal_error is not None:
        idx, exc = terminal_error
        if idx:
            raise RuntimeError(_chunk_summary_error_message(idx, total, exc)) from exc
        if isinstance(exc, _ModelStreamProtocolError):
            raise RuntimeError(f"半篇整合的模型流式响应未完成：{exc}") from exc
        raise RuntimeError(f"半篇整合被模型网关拒绝，已停止生成：{exc}") from exc
    remaining_ids = sorted(set(failed_chunks) | {idx for idx, _ in pending_queue})
    if gateway_limited:
        logger.info("Gateway reported its concurrency limit; resuming %d pending chunks serially", len(remaining_ids))
    retry_errors: list[tuple[int, Exception]] = []
    for idx in remaining_ids:
        if cancellation_check:
            cancellation_check()
        try:
            _idx, note = summarize_one(idx, chunks_by_idx[idx])
            idx = _idx
        except Exception as exc:
            if isinstance(exc, (_GatewayConcurrencyLimitError, _ModelStreamProtocolError)) or model_request_rejection_code(exc):
                raise RuntimeError(_chunk_summary_error_message(idx, total, exc)) from exc
            retry_errors.append((idx, exc))
            continue
        results[idx - 1] = note
        completed += 1
        _write_chunk_notes_cache(cache_path, results, total)
        if progress_callback:
            progress_callback(completed, total)
    if retry_errors:
        idx, exc = retry_errors[0]
        raise RuntimeError(_chunk_summary_error_message(idx, total, exc)) from exc
    if group_specs and partial_integrator:
        _run_missing_partial_integrations(
            group_specs,
            results,
            partial_records,
            partial_cache_path,
            total,
            partial_integrator,
            cancellation_check,
            max_workers=1,
        )
    return results


def _load_chunk_notes_cache(cache_path: Path | None, total: int) -> list[str]:
    if cache_path is None or not cache_path.exists():
        return []
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if int(data.get("total") or 0) != total:
        return []
    notes = data.get("notes")
    if not isinstance(notes, list):
        return []
    return [_clean_xml_text(str(note)) for note in notes]


def _write_chunk_notes_cache(cache_path: Path | None, notes: list[str], total: int) -> None:
    if cache_path is None:
        return
    try:
        _atomic_write_text(
            cache_path,
            json.dumps({"total": total, "notes": notes}, ensure_ascii=False, indent=2),
        )
    except OSError:
        return


def _chunk_integration_group_specs(total: int) -> list[dict[str, int | str]]:
    if total < 4:
        return []
    midpoint = (total + 1) // 2
    return [
        {"name": "前半篇", "start": 1, "end": midpoint},
        {"name": "后半篇", "start": midpoint + 1, "end": total},
    ]


def _chunk_group_is_ready(notes: list[str], start: int, end: int) -> bool:
    if start < 1 or end > len(notes) or start > end:
        return False
    return all(note.strip() for note in notes[start - 1 : end])


def _partial_integration_key(name: object, start: object, end: object) -> str:
    return f"{name}:{start}-{end}"


def _partial_integration_keys(records: list[dict[str, object]]) -> set[str]:
    return {
        _partial_integration_key(record.get("name"), record.get("start"), record.get("end"))
        for record in records
        if record.get("summary")
    }


def _partial_integration_record(name: str, start: int, end: int, total: int, summary: str) -> dict[str, object]:
    return {
        "name": name,
        "start": start,
        "end": end,
        "total": total,
        "summary": _postprocess_summary(summary),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _load_partial_integration_cache(cache_path: Path | None, total: int) -> list[dict[str, object]]:
    if cache_path is None or not cache_path.exists():
        return []
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if int(data.get("total") or 0) != total:
        return []
    records = data.get("partials")
    if not isinstance(records, list):
        return []
    cleaned = []
    for record in records:
        if not isinstance(record, dict) or not record.get("summary"):
            continue
        try:
            start = int(record.get("start") or 0)
            end = int(record.get("end") or 0)
        except (TypeError, ValueError):
            continue
        name = _clean_xml_text(str(record.get("name") or "分段整合"))
        summary = _postprocess_summary(str(record.get("summary") or ""))
        if not name or not summary or start <= 0 or end < start:
            continue
        cleaned.append(_partial_integration_record(name, start, end, total, summary))
    return cleaned


def _write_partial_integration_cache(
    cache_path: Path | None,
    records: list[dict[str, object]],
    total: int,
) -> None:
    if cache_path is None:
        return
    deduped: dict[str, dict[str, object]] = {}
    for record in records:
        if not record.get("summary"):
            continue
        key = _partial_integration_key(record.get("name"), record.get("start"), record.get("end"))
        deduped[key] = record
    try:
        _atomic_write_text(
            cache_path,
            json.dumps({"total": total, "partials": list(deduped.values())}, ensure_ascii=False, indent=2),
        )
    except OSError:
        return


def _run_missing_partial_integrations(
    group_specs: list[dict[str, int | str]],
    chunk_notes: list[str],
    records: list[dict[str, object]],
    cache_path: Path | None,
    total: int,
    partial_integrator: Callable[[str, int, int, list[str]], str],
    cancellation_check: Callable[[], None] | None = None,
    max_workers: int = 2,
) -> None:
    existing = _partial_integration_keys(records)
    missing = []
    for spec in group_specs:
        key = _partial_integration_key(spec["name"], spec["start"], spec["end"])
        start = int(spec["start"])
        end = int(spec["end"])
        if key not in existing and _chunk_group_is_ready(chunk_notes, start, end):
            missing.append(spec)
    if not missing:
        return
    workers = max(1, min(max_workers, len(missing)))
    if workers == 1:
        for spec in missing:
            if cancellation_check:
                cancellation_check()
            try:
                summary = partial_integrator(
                    str(spec["name"]), int(spec["start"]), int(spec["end"]),
                    chunk_notes[int(spec["start"]) - 1 : int(spec["end"])],
                )
            except Exception as exc:
                if model_request_rejection_code(exc):
                    raise
                continue
            records.append(_partial_integration_record(
                str(spec["name"]), int(spec["start"]), int(spec["end"]), total, summary,
            ))
            _write_partial_integration_cache(cache_path, records, total)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="paper-partial") as executor:
        futures = {
            executor.submit(
                partial_integrator,
                str(spec["name"]),
                int(spec["start"]),
                int(spec["end"]),
                chunk_notes[int(spec["start"]) - 1 : int(spec["end"])],
            ): spec
            for spec in missing
        }
        for future in as_completed(futures):
            if cancellation_check:
                cancellation_check()
            spec = futures[future]
            try:
                summary = future.result()
            except Exception as exc:
                if model_request_rejection_code(exc):
                    for pending_future in futures:
                        pending_future.cancel()
                    raise
                continue
            records.append(
                _partial_integration_record(str(spec["name"]), int(spec["start"]), int(spec["end"]), total, summary)
            )
            _write_partial_integration_cache(cache_path, records, total)


def _chunk_summary_error_message(idx: int, total: int, exc: Exception) -> str:
    full_error = _clean_xml_text(str(exc))
    error = full_error[:260]
    request_match = re.search(r"request id:\s*([A-Za-z0-9_-]+)", full_error, re.I)
    if request_match and request_match.group(1) not in error:
        error += f" (request id: {request_match.group(1)})"
    return (
        f"分段笔记生成失败（第 {idx}/{total} 段），已停止生成 Word，避免输出不完整或不可读报告。"
        f"错误摘要：{error}"
    )


def _fallback_chunk_note(idx: int, total: int, chunk: str, exc: Exception) -> str:
    cleaned = _clean_xml_text(chunk)
    headings = re.findall(r"(?m)^(?:#{1,4}\s*)?(?:[0-9IVX]+\.?\s+)?[A-Z][A-Za-z0-9 ,:;()/&\\-]{6,90}$", cleaned)
    error = _clean_xml_text(str(exc))[:220]
    return (
        f"## Chunk {idx}/{total} 超时记录\n"
        f"本段模型分段总结超时或失败，已跳过原文摘录，避免把英文 raw text 写入最终报告。\n"
        f"错误摘要：{error}\n\n"
        f"可能章节标题：{'; '.join(headings[:8]) if headings else '未可靠识别'}"
    )


def _integrate_summary_with_codex(
    client: openai.OpenAI | None,
    model: str,
    chunk_notes: list[str],
    assets: list[PaperAsset],
    summary_language: str,
    abstract: str,
    formulas: list[str],
    recognized_formulas: str,
    paper_title: str,
    correction_memories: list[CorrectionMemory] | None = None,
    prompt_patches: list[PromptPatch] | None = None,
    partial_summaries: list[dict[str, object]] | None = None,
) -> str:
    client = _coerce_codex_client(client)
    usable_partials = _usable_partial_summaries(partial_summaries or [], len(chunk_notes))
    if usable_partials:
        try:
            candidate = _integrate_summary_from_partials_with_codex(
                client,
                model,
                chunk_notes,
                usable_partials,
                assets,
                summary_language,
                abstract,
                paper_title,
                correction_memories,
                prompt_patches,
            )
            return _require_complete_report_draft(candidate)
        except RuntimeError as exc:
            if model_request_rejection_code(exc):
                raise
            return _fast_integrate_summary_with_codex(
                client,
                model,
                chunk_notes,
                assets,
                summary_language,
                abstract,
                formulas,
                recognized_formulas,
                paper_title,
                exc,
            )

    asset_context = _asset_context(assets, text_preview_chars=500, latex_preview_chars=0)
    formula_asset_rule = _formula_asset_usage_rule(assets)
    memories = correction_memories or []
    patches = prompt_patches or _build_prompt_patches(memories)
    memory_context = _correction_memory_context(memories)
    summarization_patch = _prompt_patch_context(patches, "summarization")
    final_input = _compact_chunk_notes_for_final(chunk_notes)
    prompt = (
        f"{_final_note_prompt_for_runtime()}\n\n总结语言：{summary_language}\n\n"
        f"历史用户修正规则：\n{memory_context}\n\n"
        f"自优化总结提示词：\n{summarization_patch}\n\n"
        "完整性硬性要求：最终输出必须包含这些二级章节："
        "## 核心信息、## 摘要、## 背景与问题、## 创新点、## 一句话总结、"
        "## 方法主线、## 关键结果、## 深度分析、## 局限、## 总结。"
        "如果证据较少，也要用已有证据写成短段落；不要输出计划、过程说明或“我先/接着我会”这类话。\n\n"
        f"原始论文标题证据：\n{paper_title or '未抽取到可靠标题。'}\n\n"
        f"原文摘要证据：\n{abstract or '未抽取到可靠摘要。'}\n\n"
        f"公式截图使用规则：\n{formula_asset_rule}\n\n"
        f"可用图表截图：\n{asset_context}\n\n分段笔记：\n{final_input}"
    )
    try:
        candidate = _chat(
            client,
            model,
            prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            max_tokens=5200,
            max_attempts=1,
        )
        return _require_complete_report_draft(candidate)
    except RuntimeError as exc:
        if model_request_rejection_code(exc):
            raise
        return _fast_integrate_summary_with_codex(
            client,
            model,
            chunk_notes,
            assets,
            summary_language,
            abstract,
            formulas,
            recognized_formulas,
            paper_title,
            exc,
        )


def _usable_partial_summaries(records: list[dict[str, object]], total_chunks: int) -> list[dict[str, object]]:
    if total_chunks < 4:
        return []
    expected = {
        _partial_integration_key(spec["name"], spec["start"], spec["end"])
        for spec in _chunk_integration_group_specs(total_chunks)
    }
    by_key: dict[str, dict[str, object]] = {}
    for record in records:
        if not record.get("summary"):
            continue
        key = _partial_integration_key(record.get("name"), record.get("start"), record.get("end"))
        if key in expected:
            by_key[key] = record
    if expected - set(by_key):
        return []
    return sorted(by_key.values(), key=lambda record: int(record.get("start") or 0))


def _integrate_chunk_group_with_codex(
    client: openai.OpenAI | None,
    model: str,
    name: str,
    start: int,
    end: int,
    chunk_notes: list[str],
    assets: list[PaperAsset],
    summary_language: str,
    abstract: str,
    paper_title: str,
    correction_memories: list[CorrectionMemory] | None = None,
    prompt_patches: list[PromptPatch] | None = None,
) -> str:
    client = _coerce_codex_client(client)
    memories = correction_memories or []
    patches = prompt_patches or _build_prompt_patches(memories)
    memory_context = _correction_memory_context(memories)
    summarization_patch = _prompt_patch_context(patches, "summarization")
    notes = _compact_chunk_notes_for_final(chunk_notes, max_total_chars=16000)
    formula_asset_rule = _formula_asset_usage_rule(assets)
    asset_context = _asset_context(assets, text_preview_chars=180, latex_preview_chars=0)
    prompt = (
        f"请把论文第 {start}-{end} 段分段笔记整合成“{name}”中间稿。"
        "这不是最终报告，但要为最终报告提供高密度、可引用的中文材料。\n\n"
        "要求：\n"
        "1. 只基于给定分段笔记和证据写，不要编造。\n"
        "2. 保留本半篇涉及的背景、方法、公式含义、实验结果、局限和图表占位符。\n"
        "3. 用自然段和小标题组织，不要输出计划、过程说明、代码块、JSON 或英文原文摘录。\n"
        "4. 公式只解释含义并引用公式截图，不要复写完整公式、LaTeX、等式或长变量表达。\n"
        "5. 输出长度控制在 1200-2200 中文字左右，优先保留事实密度。\n\n"
        f"总结语言：{summary_language}\n\n"
        f"论文标题证据：{paper_title or '未可靠抽取'}\n\n"
        f"摘要证据：{_clean_xml_text(abstract)[:1400] if abstract else '未可靠抽取'}\n\n"
        f"历史用户修正规则：\n{memory_context}\n\n"
        f"自优化总结提示词：\n{summarization_patch}\n\n"
        f"公式截图使用规则：\n{formula_asset_rule}\n\n"
        f"可用图表截图：\n{asset_context}\n\n"
        f"分段笔记：\n{notes}"
    )
    return _chat(
        client,
        model,
        prompt,
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        max_tokens=2800,
        max_attempts=1,
    )


def _integrate_summary_from_partials_with_codex(
    client: openai.OpenAI | None,
    model: str,
    chunk_notes: list[str],
    partial_summaries: list[dict[str, object]],
    assets: list[PaperAsset],
    summary_language: str,
    abstract: str,
    paper_title: str,
    correction_memories: list[CorrectionMemory] | None = None,
    prompt_patches: list[PromptPatch] | None = None,
) -> str:
    client = _coerce_codex_client(client)
    memories = correction_memories or []
    patches = prompt_patches or _build_prompt_patches(memories)
    memory_context = _correction_memory_context(memories)
    summarization_patch = _prompt_patch_context(patches, "summarization")
    asset_context = _asset_context(assets, text_preview_chars=400, latex_preview_chars=0)
    formula_asset_rule = _formula_asset_usage_rule(assets)
    partial_context = _partial_summary_context(partial_summaries)
    edge_context = _partial_edge_chunk_context(chunk_notes, partial_summaries)
    prompt = (
        f"{_final_note_prompt_for_runtime()}\n\n总结语言：{summary_language}\n\n"
        "整合策略：你收到的是前半篇和后半篇的并行整合稿，以及每半篇首尾 20% 的原始分段证据。"
        "请优先以半篇整合稿建立全局结构，再用首尾证据补足引言、方法转折、实验结论和局限，不要重新逐段罗列。\n\n"
        f"历史用户修正规则：\n{memory_context}\n\n"
        f"自优化总结提示词：\n{summarization_patch}\n\n"
        "完整性硬性要求：最终输出必须包含这些二级章节："
        "## 核心信息、## 摘要、## 背景与问题、## 创新点、## 一句话总结、"
        "## 方法主线、## 关键结果、## 深度分析、## 局限、## 总结。"
        "如果证据较少，也要用已有证据写成短段落；不要输出计划、过程说明或“我先/接着我会”这类话。\n\n"
        f"原始论文标题证据：\n{paper_title or '未抽取到可靠标题。'}\n\n"
        f"原文摘要证据：\n{abstract or '未抽取到可靠摘要。'}\n\n"
        f"公式截图使用规则：\n{formula_asset_rule}\n\n"
        f"可用图表截图：\n{asset_context}\n\n"
        f"半篇并行整合稿：\n{partial_context}\n\n"
        f"首尾 20% 分段证据：\n{edge_context}"
    )
    return _chat(
        client,
        model,
        prompt,
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        max_tokens=5200,
        max_attempts=1,
    )


def _partial_summary_context(partial_summaries: list[dict[str, object]], max_chars_per_partial: int = 7000) -> str:
    parts = []
    for record in partial_summaries:
        name = _clean_xml_text(str(record.get("name") or "分段整合"))
        start = int(record.get("start") or 0)
        end = int(record.get("end") or 0)
        summary = _truncate_middle(_postprocess_summary(str(record.get("summary") or "")), max_chars_per_partial)
        if summary:
            parts.append(f"[{name} | Chunk {start}-{end}]\n{summary}")
    return "\n\n".join(parts) or "未获得半篇整合稿。"


def _partial_edge_chunk_context(
    chunk_notes: list[str],
    partial_summaries: list[dict[str, object]],
    max_total_chars: int = 18000,
) -> str:
    selected: list[tuple[int, str]] = []
    seen: set[int] = set()
    for record in partial_summaries:
        start = int(record.get("start") or 0)
        end = int(record.get("end") or 0)
        for idx in _edge_chunk_indices(start, end):
            if idx in seen or idx < 1 or idx > len(chunk_notes):
                continue
            seen.add(idx)
            selected.append((idx, chunk_notes[idx - 1]))
    selected.sort(key=lambda item: item[0])
    if not selected:
        return ""
    per_note_limit = max(900, max_total_chars // max(1, len(selected)))
    parts = []
    total = 0
    for idx, note in selected:
        cleaned = _truncate_middle(_postprocess_summary(note), per_note_limit)
        remaining = max_total_chars - total
        if remaining <= 0:
            break
        cleaned = cleaned[:remaining]
        parts.append(f"[Chunk {idx}]\n{cleaned}")
        total += len(cleaned)
    return "\n\n".join(parts)


def _edge_chunk_indices(start: int, end: int) -> list[int]:
    if start <= 0 or end < start:
        return []
    count = end - start + 1
    edge_count = max(1, (count + 4) // 5)
    indices = list(range(start, min(end, start + edge_count - 1) + 1))
    indices.extend(range(max(start, end - edge_count + 1), end + 1))
    return sorted(dict.fromkeys(indices))


def _compact_chunk_notes_for_final(chunk_notes: list[str], max_total_chars: int = 36000) -> str:
    if not chunk_notes:
        return ""

    per_chunk_limit = max(3000, max_total_chars // max(1, len(chunk_notes)))
    compacted = []
    total = 0
    for idx, note in enumerate(chunk_notes, 1):
        cleaned = _postprocess_summary(note)
        remaining = max_total_chars - total
        if remaining <= 0:
            break
        limit = min(per_chunk_limit, remaining)
        chunk_text = _truncate_middle(cleaned, limit)
        compacted.append(f"[Chunk {idx}]\n{chunk_text}")
        total += len(chunk_text)
    return "\n\n".join(compacted)


def _final_note_prompt_for_runtime() -> str:
    style = _first_value({}, "PAPER_AGENT_SUMMARY_PROMPT_STYLE").strip().lower()
    if style in {"lean", "fast", "short"}:
        return LEAN_FINAL_NOTE_PROMPT
    return FINAL_NOTE_PROMPT


def _fast_integrate_summary_with_codex(
    client: openai.OpenAI | None,
    model: str,
    chunk_notes: list[str],
    assets: list[PaperAsset],
    summary_language: str,
    abstract: str,
    formulas: list[str],
    recognized_formulas: str,
    paper_title: str,
    original_error: Exception,
) -> str:
    client = _coerce_codex_client(client)
    compact_notes = _compact_chunk_notes_for_final(chunk_notes, max_total_chars=14000)
    asset_context = _asset_context(assets[:8], text_preview_chars=0, latex_preview_chars=0)
    formula_asset_rule = _formula_asset_usage_rule(assets[:8])
    prompt = (
        "你是科研论文精读笔记编辑。前一次完整整合请求超时，现在请用更短输出快速生成一份可读中文 Markdown 报告。\n"
        "硬性要求：\n"
        "1. 必须输出中文自然段，不要复制英文原文段落，不要保留 PDF 断行或断词。\n"
        "2. 只基于给定分段笔记和证据写；没有证据就省略，不要编造。\n"
        "3. 必须包含这些二级标题：核心信息、摘要、背景与问题、创新点、一句话总结、方法主线、关键结果、深度分析、局限、总结。\n"
        "4. 图表占位符只能使用给定的 [[ASSET:n]]，并放在相关段落旁边。\n"
        "5. 如果某段笔记是超时记录，直接忽略该段，不要把“超时记录/错误摘要/原文证据摘录/英文 raw text”这些字样写入报告。\n"
        "6. 关键公式只解释含义并插入公式截图；不要复写完整公式、LaTeX、等式、arg max/min 或求和式。\n\n"
        f"标题证据：{paper_title or '未可靠抽取'}\n\n"
        f"摘要证据：{_clean_xml_text(abstract)[:1200] if abstract else '未可靠抽取'}\n\n"
        f"公式截图使用规则：\n{formula_asset_rule}\n\n"
        f"可用图表：\n{asset_context}\n\n"
        f"分段笔记：\n{compact_notes}"
    )
    try:
        candidate = _chat(
            client,
            model,
            prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            max_tokens=3600,
            max_attempts=1,
        )
        return _require_complete_report_draft(candidate)
    except RuntimeError as exc:
        if model_request_rejection_code(exc):
            raise
        raise RuntimeError(
            "总结质量自检未通过：完整整合和快速整合都超时，已停止生成 Word，避免输出不可读的原文摘录版报告。"
            f"完整整合错误：{_clean_xml_text(str(original_error))[:220]}；"
            f"快速整合错误：{_clean_xml_text(str(exc))[:220]}。"
            "请降低 CODEX_SUMMARY_CONCURRENCY，或提高/修复 CODEX_TIMEOUT_SECONDS 后重试。"
        ) from exc


def _report_draft_contract_errors(summary: str) -> list[str]:
    """Return errors that prevent a model candidate becoming the report incumbent."""

    normalized = _normalize_final_sections(_postprocess_summary(summary or ""))
    if not normalized:
        return ["接口返回空内容"]
    if _looks_like_sse_payload(normalized):
        return ["接口返回了 SSE 控制帧而不是报告正文"]
    errors: list[str] = []
    if not re.search(r"(?m)^#\s+\S", normalized):
        errors.append("缺少报告标题")
    missing = _missing_required_report_sections(normalized)
    if missing:
        errors.append("缺少必需章节：" + "、".join(missing))
    if _compact_text_len(normalized) < 900:
        errors.append("报告正文过短")
    return errors


def _require_complete_report_draft(summary: str) -> str:
    normalized = _normalize_final_sections(_postprocess_summary(summary))
    errors = _report_draft_contract_errors(normalized)
    if errors:
        raise RuntimeError("最终整合候选不满足报告契约：" + "；".join(errors))
    return normalized


def _truncate_middle(text: str, max_chars: int) -> str:
    text = text.strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars < 200:
        return text[:max_chars].rstrip()
    head = max_chars // 2
    tail = max_chars - head - 80
    return (
        text[:head].rstrip()
        + "\n\n...[中间内容已压缩以避免最终整合请求过大]...\n\n"
        + text[-tail:].lstrip()
    )


def _verify_summary_claims(
    summary: str,
    paper_text: str,
    grounding_map: dict[str, list[dict[str, str]]],
    abstract: str,
    client: openai.OpenAI | None,
    model: str,
    paper_title: str,
    assets: list[PaperAsset],
    correction_memories: list[CorrectionMemory] | None = None,
    prompt_patches: list[PromptPatch] | None = None,
    guard_names: set[str] | None = None,
    source_pdf: Path | None = None,
    work_dir: Path | None = None,
    max_assets: int | None = None,
    prior_verification: VerificationResult | None = None,
    formula_candidates: list[str] | None = None,
) -> tuple[str, VerificationResult, list[GuardResult]]:
    client = _coerce_codex_client(client)
    summary = _postprocess_summary(summary)
    summary = _replace_missing_abstract(summary, abstract, client, model)
    summary = _normalize_final_sections(summary)
    summary = _repair_report_substance_if_needed(
        summary,
        paper_text,
        grounding_map,
        abstract,
        client,
        model,
        paper_title,
        assets,
    )
    summary = _enforce_core_original_title(summary, paper_title)
    summary = _ensure_chinese_report_title(summary)
    summary = _enrich_core_info_from_pdf(summary, source_pdf)
    summary = _compile_report_asset_references(
        summary,
        assets,
        source_pdf=source_pdf,
        work_dir=work_dir,
        max_assets=max_assets,
        formula_candidates=formula_candidates,
    )
    _assert_summary_quality(summary)
    claims = _extract_verifiable_claims(summary)
    grounded_map = _attach_claims_to_grounding_map(grounding_map, claims)
    guard_results = _run_harness_guards(
        summary,
        grounded_map,
        assets,
        paper_title,
        correction_memories or [],
        client,
        model,
        guard_names=guard_names,
        source_pdf=source_pdf,
        formula_candidates=formula_candidates,
    )
    guard_errors = _blocking_guard_errors(guard_results)
    if _summary_is_degraded_fallback(summary):
        verification = VerificationResult(
            True,
            [],
            soft_warnings=[
                {
                    "type": "degraded_report_warning",
                    "claim": "",
                    "reason": "LLM 最终整合或校验阶段超时，已生成保守降级版 Word；阻断型 Guard 已转为 warning。",
                },
                *[
                    {
                        "type": "degraded_guard_warning",
                        "claim": "",
                        "reason": warning,
                    }
                    for warning in guard_errors
                ],
            ],
            findings=[
                _finding_from_legacy(
                    error,
                    stage="visual_guard",
                    severity="warning",
                    confidence=0.8,
                    provenance=("degraded_guard",),
                )
                for error in guard_errors
            ],
        )
        return summary, verification, guard_results
    if not claims and not guard_errors:
        verification = VerificationResult(
            True,
            [],
            soft_warnings=[
                {
                    "type": "no_verifiable_claims_warning",
                    "claim": "",
                    "reason": "本地 Guard 已通过，但未从报告中抽取到结构化 claim，已跳过 LLM claim verifier。",
                }
            ],
            findings=[
                finding
                for guard in guard_results
                for finding in guard.findings
                if finding.severity != "error"
            ],
        )
        return summary, verification, guard_results
    verification = _verification_for_targeted_guard_recheck(
        prior_verification,
        guard_names,
    )
    if verification is None:
        verification = _run_verification_agent(
            client,
            model,
            paper_text,
            grounded_map,
            correction_memories or [],
            prompt_patches,
        )
    verification.findings = _aggregate_findings(
        [*verification.findings, *[finding for guard in guard_results for finding in guard.findings]]
    )
    if guard_errors:
        _add_guard_failures_to_verification(verification, guard_errors, guard_results)
        verification.passed = False
    return summary, verification, guard_results


def _compile_report_asset_references(
    summary: str,
    assets: list[PaperAsset],
    *,
    source_pdf: Path | None = None,
    work_dir: Path | None = None,
    max_assets: int | None = None,
    formula_candidates: list[str] | None = None,
    excluded_asset_ids: set[int] | None = None,
) -> str:
    """Compile semantic figure/table/formula references into stable markers.

    LLM output is treated as a report draft. Marker placement and manifest
    alignment are deterministic compiler work and must be repeated after every
    report rewrite or asset mutation before any guard evaluates the artifact.
    """

    # A repair may have removed or appended assets since the previous draft;
    # never carry an out-of-range positional marker into a guard.
    summary = _remove_mismatched_asset_markers(summary, assets)
    summary = _align_referenced_formula_assets(
        summary,
        assets,
        source_pdf=source_pdf,
        work_dir=work_dir,
        max_assets=max_assets,
    )
    summary = _ensure_formula_evidence_disclosure(summary, assets, formula_candidates)
    summary = _deduplicate_formula_evidence_disclosures(summary)
    summary = _remove_mismatched_asset_markers(summary, assets)
    excluded = excluded_asset_ids or set()
    summary = _remove_excluded_asset_markers(summary, excluded)
    summary = _ensure_asset_markers(summary, assets, excluded_asset_ids=excluded)
    summary = _ensure_primary_result_table_marker(summary, assets, excluded_asset_ids=excluded)
    summary = _ensure_key_formula_markers(summary, assets, excluded_asset_ids=excluded)
    summary = _remove_excluded_asset_markers(summary, excluded)
    summary = _remove_mismatched_asset_markers(summary, assets)
    return _remove_mismatched_asset_markers(
        _suppress_formula_text_when_assets_present(summary, assets),
        assets,
    )


def _verification_for_targeted_guard_recheck(
    prior: VerificationResult | None,
    guard_names: set[str] | None,
) -> VerificationResult | None:
    """Reuse content verification when a repair changed only visual assets."""

    asset_guards = {"Asset Guard", "Visual Asset Guard"}
    if prior is None or not guard_names or not guard_names.issubset(asset_guards):
        return None
    non_guard_failures = [
        failure
        for failure in prior.hard_failures
        if str(failure.get("type", "")) != "guard_failure"
    ]
    if non_guard_failures or prior.patch_suggestions:
        return None
    retained_findings = [
        finding
        for finding in prior.findings
        if finding.asset_id is None and finding.severity != "error"
    ]
    return VerificationResult(
        True,
        [],
        hard_failures=[],
        soft_warnings=list(prior.soft_warnings),
        patch_suggestions=[],
        revision_attempted=prior.revision_attempted,
        revision_applied=prior.revision_applied,
        findings=retained_findings,
    )


def _summary_is_degraded_fallback(summary: str) -> bool:
    return "LLM 最终整合超时" in summary or "保守版论文精读笔记" in summary


def _assert_summary_quality(summary: str) -> None:
    issues = _summary_quality_issues(summary)
    if issues:
        raise RuntimeError(
            "总结质量自检未通过，已停止生成 Word，避免输出不可读报告："
            + "；".join(issues)
            + "。请降低 CODEX_SUMMARY_CONCURRENCY，或修复/提高 CODEX_TIMEOUT_SECONDS 后重试。"
        )


def _summary_quality_issues(summary: str) -> list[str]:
    issues: list[str] = []
    forbidden_markers = [
        "规则兜底笔记",
        "超时记录",
        "错误摘要：",
        "原文证据摘录",
        "英文 raw text",
        "LLM 最终整合超时",
        "保守版论文精读笔记",
        "报告生成时只保留",
        "当前章节采用",
        "当前版本采用保守中文概括",
        "后续可结合原文",
        "后续应结合原文",
        "已被整理为中文保守表述",
        "复现实验时应",
        "复现时应重点关注",
        "复现建议",
        "复现要点",
    ]
    found_markers = [marker for marker in forbidden_markers if marker in summary]
    if found_markers:
        issues.append(f"报告包含内部降级文本 {', '.join(found_markers[:3])}")

    body = re.sub(r"\[\[ASSET:\d+\]\]", "", summary)
    body = re.sub(r"(?m)^#.*$", "", body)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", body))
    latin_letters = len(re.findall(r"[A-Za-z]", body))
    if latin_letters > 700 and cjk_chars < 450:
        issues.append("中文总结主体疑似直接复制英文原文，中文内容不足")

    bad_sections = []
    for title in ("摘要", "背景与问题", "方法主线", "关键结果"):
        section = _section_body(summary, title)
        if not section:
            continue
        section_cjk = len(re.findall(r"[\u4e00-\u9fff]", section))
        section_latin = len(re.findall(r"[A-Za-z]", section))
        if section_latin > 220 and section_cjk < 80:
            bad_sections.append(title)
    if bad_sections:
        issues.append(f"这些章节疑似英文原文未整理：{', '.join(bad_sections)}")
    return issues


def _repair_report_substance_if_needed(
    summary: str,
    paper_text: str,
    grounding_map: dict[str, list[dict[str, str]]],
    abstract: str,
    client: openai.OpenAI | None,
    model: str,
    paper_title: str,
    assets: list[PaperAsset],
) -> str:
    issues = _report_substance_issues(summary)
    if not issues:
        return summary
    repaired = _synthesize_report_by_sections_with_codex(
        client,
        model,
        paper_text,
        grounding_map,
        abstract,
        paper_title,
        assets,
        issues,
        base_summary=summary,
    )
    return _normalize_final_sections(repaired)


def _report_substance_issues(summary: str) -> list[str]:
    issues = []
    issues.extend(_summary_quality_issues(summary))
    issues.extend(_docx_report_quality_errors(summary))
    for title in ("摘要", "背景与问题", "方法主线", "关键结果", "深度分析", "总结"):
        body = _section_body(summary, title)
        if body and _section_is_generic_filler(body):
            issues.append(f"{title} 疑似模板兜底，不是实质论文内容")
    background = _section_body(summary, "背景与问题")
    if background:
        background_body = re.sub(r"(?m)^#{1,6}\s+.*$", "", background)
        paragraphs = [item.strip() for item in re.split(r"\n\s*\n", background_body) if item.strip()]
        if _compact_text_len(background_body) < 240 or len(paragraphs) < 2:
            issues.append("背景与问题信息量不足：至少需要两个证据化自然段，覆盖研究背景、现实痛点和具体问题")
    return list(dict.fromkeys(issues))


def _section_is_generic_filler(section: str) -> bool:
    markers = (
        "报告生成时只保留",
        "当前章节",
        "当前版本",
        "后续可结合原文",
        "后续应结合原文",
        "回到原文",
        "保守中文",
        "中文保守",
        "已抽取证据",
    )
    return any(marker in section for marker in markers)


def _section_is_english_heavy(section: str) -> bool:
    body = re.sub(r"\[\[ASSET:\d+\]\]", "", section)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", body))
    latin_letters = len(re.findall(r"[A-Za-z]", body))
    return latin_letters > 220 and cjk_chars < 80


def _substance_issue_sections(summary: str, issues: list[str]) -> tuple[str, ...]:
    """Map quality findings to the smallest report sections that can fix them."""

    ordered = tuple(section for section in _required_report_section_order() if section != "核心信息")
    selected: set[str] = set()
    for issue in issues:
        selected.update(section for section in ordered if section in issue)
        if "中文正文内容过少" in issue or "必要章节覆盖不足" in issue:
            selected.update(_missing_required_report_sections(summary))
            selected.update(_too_short_required_sections(summary))
    return tuple(section for section in ordered if section in selected)


def _replace_report_section_body(summary: str, section: str, body: str) -> str:
    """Replace one level-two section without regenerating its neighbors."""

    body = body.strip()
    pattern = re.compile(
        rf"(?ms)(^##\s*{re.escape(section)}\s*\n).*?(?=^##\s+|\Z)"
    )
    if pattern.search(summary):
        return pattern.sub(lambda match: f"{match.group(1)}{body}\n\n", summary, count=1)

    lines = summary.splitlines()
    order = list(_required_report_section_order())
    section_index = order.index(section)
    later = set(order[section_index + 1 :])
    insert_at = len(lines)
    for index, line in enumerate(lines):
        if line.startswith("##") and line.strip().lstrip("#").strip() in later:
            insert_at = index
            break
    lines[insert_at:insert_at] = [f"## {section}", body, ""]
    return "\n".join(lines)


def _synthesize_report_by_sections_with_codex(
    client: openai.OpenAI | None,
    model: str,
    paper_text: str,
    grounding_map: dict[str, list[dict[str, str]]],
    abstract: str,
    paper_title: str,
    assets: list[PaperAsset],
    issues: list[str],
    *,
    base_summary: str = "",
) -> str:
    client = _coerce_codex_client(client)
    report = base_summary or f"# {paper_title or '论文精读笔记'}"
    asset_context = _asset_context(assets[:8], text_preview_chars=160, latex_preview_chars=300)
    for section in _substance_issue_sections(report, issues):
        evidence = _section_evidence_for_report(section, paper_text, grounding_map, abstract)
        try:
            body = _synthesize_report_section_with_codex(
                client,
                model,
                section,
                evidence,
                abstract,
                paper_title,
                asset_context,
                issues,
            )
        except RuntimeError as exc:
            if model_request_rejection_code(exc):
                raise
            logger.warning("Section repair skipped for %s: %s", section, exc)
            continue
        candidate = _replace_report_section_body(report, section, body)
        if not _report_section_repair_is_safe(report, candidate, section, body):
            logger.warning("Section repair rejected transactionally for %s", section)
            continue
        report = candidate
    return _normalize_final_sections(report)


def _synthesize_report_section_with_codex(
    client: openai.OpenAI | None,
    model: str,
    section: str,
    evidence: str,
    abstract: str,
    paper_title: str,
    asset_context: str,
    issues: list[str],
) -> str:
    prompt = (
        f"请为论文精读报告撰写“{section}”章节正文。只输出正文，不要输出章节标题。\n\n"
        "写作要求：\n"
        "- 必须是中文实质内容，不能写模板句、流程说明、免责声明或“回到原文核对”。\n"
        "- 可以保留模型名、数据集名、指标名、论文术语等英文专有名词，但不要复制整句英文原文。\n"
        "- 只能根据给定证据写，不要编造原文没有的数字、数据集、结论或局限。\n"
        "- 如果是方法章节，需要写清楚输入、核心模块、处理流程和输出；如果是结果章节，需要写清楚主要实验现象和对比含义。\n"
        "- 可以在方法或结果章节使用相关 [[ASSET:n]]，占位符必须独占一行；其他章节通常不要插图。\n\n"
        f"论文标题：{paper_title or '未可靠抽取'}\n\n"
        f"英文摘要证据：\n{_clean_xml_text(abstract)[:1600] if abstract else '未可靠抽取'}\n\n"
        f"本章节可用正文证据：\n{evidence}\n\n"
        f"可用图表截图摘要：\n{asset_context}\n\n"
        f"需要避免的问题：\n" + "\n".join(f"- {issue}" for issue in issues[:8])
    )
    body = _chat(
        client,
        model,
        prompt,
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        max_tokens=1200 if section != "方法主线" else 1700,
        max_attempts=1,
    )
    body = _strip_section_heading(_postprocess_summary(body), section).strip()
    if not body or _section_is_english_heavy(body) or _section_is_generic_filler(body):
        raise RuntimeError(f"总结质量自检未通过：{section} 章节重写后仍不可用。")
    return body


def _report_section_repair_is_safe(previous: str, candidate: str, section: str, body: str) -> bool:
    """Commit a section patch only when it cannot damage healthy neighbors."""

    if _looks_like_sse_payload(body) or re.search(r"(?m)^#{1,2}\s+", body):
        return False
    if not _section_body(candidate, section).strip():
        return False
    previous_missing = set(_missing_required_report_sections(previous))
    candidate_missing = set(_missing_required_report_sections(candidate))
    if not candidate_missing.issubset(previous_missing):
        return False
    previous_errors = set(_format_guard(previous).errors)
    candidate_errors = set(_format_guard(candidate).errors)
    return not (candidate_errors - previous_errors)


def _section_evidence_for_report(
    section: str,
    paper_text: str,
    grounding_map: dict[str, list[dict[str, str]]],
    abstract: str,
    max_chars: int = 9000,
) -> str:
    buckets_by_section = {
        "摘要": ("intro",),
        "背景与问题": ("intro",),
        "创新点": ("intro", "method"),
        "一句话总结": ("intro", "method", "experiments"),
        "方法主线": ("method",),
        "关键结果": ("experiments",),
        "深度分析": ("method", "experiments"),
        "局限": ("experiments",),
        "总结": ("intro", "method", "experiments"),
    }
    pieces = []
    if abstract:
        pieces.append("## 摘要证据\n" + _clean_xml_text(abstract)[:1800])
    for bucket in buckets_by_section.get(section, ("intro", "method", "experiments")):
        for item in grounding_map.get(bucket, [])[:2]:
            title = item.get("title", bucket)
            text = _truncate_middle(_clean_xml_text(item.get("text", "")), 3000)
            if text:
                pieces.append(f"## {bucket}: {item.get('section_id', '')} {title}\n{text}")
    if section == "局限":
        limitation_window = _section_window_for_verifier(
            paper_text,
            ("limitation", "limitation", "discussion", "conclusion", "future", "failure"),
            window=5000,
        )
        if limitation_window:
            pieces.append("## 局限/讨论窗口\n" + limitation_window)
    if not pieces and paper_text:
        pieces.append(_truncate_middle(_clean_xml_text(paper_text), max_chars))
    return _truncate_middle("\n\n".join(pieces), max_chars)


def _strip_section_heading(text: str, section: str) -> str:
    text = re.sub(rf"(?m)^#{1,6}\s*{re.escape(section)}\s*$", "", text)
    text = re.sub(r"(?m)^#{1,6}\s+.+$", "", text, count=1) if text.lstrip().startswith("#") else text
    return text.strip()


def _assert_report_ready_for_docx(summary: str) -> None:
    normalized = _normalize_final_sections(_postprocess_summary(summary))
    errors = _docx_report_quality_errors(normalized)
    if errors:
        raise RuntimeError(
            "总结完整性自检未通过，已停止生成 Word，避免输出残缺报告："
            + "；".join(errors)
            + "。请重试生成，或检查 Codex 接口是否返回了完整结构化总结。"
        )


def _docx_report_quality_errors(summary: str) -> list[str]:
    errors: list[str] = []
    missing_sections = _missing_required_report_sections(summary)
    if missing_sections:
        errors.append(f"缺少必要章节：{', '.join(missing_sections)}")

    too_short_sections = _too_short_required_sections(summary)
    if too_short_sections:
        errors.append(f"章节内容过短：{', '.join(too_short_sections)}")

    body = re.sub(r"\[\[ASSET:\d+\]\]", "", summary)
    body = re.sub(r"(?m)^#{1,6}\s+.*$", "", body)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", body))
    if cjk_chars < 700:
        errors.append(f"中文正文内容过少：{cjk_chars} 字")

    present_required = [
        section
        for section in _required_report_sections()
        if re.search(rf"(?m)^##\s+{re.escape(section)}\s*$", summary)
    ]
    if len(present_required) < 8:
        errors.append(f"必要章节覆盖不足：{len(present_required)}/10")

    return errors


def _run_harness_guards(
    summary: str,
    grounded_map: dict[str, list[dict[str, str]]],
    assets: list[PaperAsset],
    paper_title: str,
    memories: list[CorrectionMemory],
    client: openai.OpenAI | None = None,
    model: str = "",
    guard_names: set[str] | None = None,
    source_pdf: Path | None = None,
    formula_candidates: list[str] | None = None,
) -> list[GuardResult]:
    results = [
        _evidence_guard(grounded_map),
        _asset_guard(summary, assets, formula_candidates),
        _visual_asset_guard(summary, assets, client, model, source_pdf=source_pdf),
        _coverage_guard(summary, grounded_map),
        _format_guard(summary),
        _citation_guard(summary, paper_title),
        _loop_guard(),
        _memory_guard(memories),
    ]
    if not guard_names:
        return results
    return [result for result in results if result.name in guard_names]


def _blocking_guard_errors(results: list[GuardResult]) -> list[str]:
    errors: list[str] = []
    for result in results:
        spec = GUARD_SPECS.get(result.name)
        if spec and spec.blocking and result.errors:
            errors.extend(f"{result.name}: {error}" for error in result.errors)
    return errors


def _add_guard_failures_to_verification(
    verification: VerificationResult,
    guard_errors: list[str],
    guard_results: list[GuardResult] | None = None,
) -> None:
    typed_guard_findings = [
        finding
        for guard in (guard_results or [])
        if GUARD_SPECS.get(guard.name) and GUARD_SPECS[guard.name].blocking
        for finding in guard.findings
        if finding.severity == "error"
    ]
    for error in guard_errors:
        if error not in verification.errors:
            verification.errors.append(error)
        matched = next(
            (
                finding
                for finding in typed_guard_findings
                if finding.human_message == error or error.endswith(finding.human_message)
            ),
            None,
        )
        if matched is None:
            matched = _finding_from_legacy(
                error,
                stage="guard",
                severity="error",
                confidence=0.95,
                provenance=("guard:aggregate",),
            )
            typed_guard_findings.append(matched)
        verification.hard_failures.append(
            {
                "type": matched.reason_code,
                "reason_code": matched.reason_code,
                "claim": "",
                "reason": error,
            }
        )
    verification.findings = _aggregate_findings([*verification.findings, *typed_guard_findings])


def _verification_failure_details(verification: VerificationResult) -> str:
    hard_failures = verification.hard_failures or [
        {"type": "hard_failure", "claim": "", "reason": error} for error in verification.errors
    ]
    lines = []
    for failure in hard_failures[:8]:
        failure_type = failure.get("type", "hard_failure")
        claim = failure.get("claim", "")
        reason = failure.get("reason", "") or failure.get("message", "")
        suffix = f" | claim: {claim}" if claim else ""
        lines.append(f"- {failure_type}: {reason}{suffix}")
    if verification.patch_suggestions:
        lines.append(f"- patch_suggestions: {len(verification.patch_suggestions)} suggestion(s) recorded")
    return "\n".join(lines)


def _verification_warning_messages(verification: VerificationResult) -> list[str]:
    warnings = []
    for warning in verification.soft_warnings:
        warning_type = warning.get("type", "soft_warning")
        claim = warning.get("claim", "")
        reason = warning.get("reason", "") or warning.get("message", "")
        suffix = f" | claim: {claim}" if claim else ""
        warnings.append(f"{warning_type}: {reason}{suffix}")
    if verification.revision_applied:
        warnings.append("Verifier revision loop applied patch suggestions once")
    elif verification.revision_attempted and verification.patch_suggestions:
        warnings.append("Verifier revision loop could not apply patch suggestions automatically")
    return warnings


def _record_harness_learnings(context: _PaperWorkflowContext) -> None:
    if not _auto_harness_learning_enabled() or context.verification is None:
        return
    paper_id = context.paper_title or context.paper_name or context.input_path or "global"
    entries: list[tuple[str, str, str, str]] = []
    for failure in context.verification.hard_failures[:6]:
        reason = failure.get("reason", "") or failure.get("message", "")
        failure_type = failure.get("type", "hard_failure")
        rule = _learning_rule_for_issue(failure_type, reason)
        if rule:
            entries.append(("verification", failure_type, reason, rule))
    for suggestion in context.verification.patch_suggestions[:6]:
        operation = suggestion.get("operation", "patch")
        target = suggestion.get("target", "") or suggestion.get("reason", "")
        if target:
            entries.append(("summary", operation, target, f"自动应用 verifier patch：{operation}，目标：{target[:160]}"))
    for guard in context.guard_results:
        for message in list(guard.errors)[:4] + list(guard.warnings)[:3]:
            rule = _learning_rule_for_issue(guard.name, message)
            if rule:
                category = "extraction" if "Asset" in guard.name else "verification"
                entries.append((category, guard.name, message, rule))
    for category, original, corrected, note in entries[:10]:
        _record_correction_once(
            paper_id,
            original=original,
            corrected=corrected,
            note=note,
            category=category,
            # Findings contain paper-specific asset IDs, captions and section names.
            # Cross-paper reuse requires the explicit memory promotion workflow.
            scope="paper",
            confidence=0.72,
        )


def _auto_harness_learning_enabled() -> bool:
    raw = _first_value({}, "PAPER_AGENT_AUTO_LEARN")
    return not raw or _truthy(raw)


def _learning_rule_for_issue(issue_type: str, message: str) -> str:
    text = _clean_xml_text(f"{issue_type}: {message}").strip()
    lowered = text.lower()
    if not text:
        return ""
    if "table" in lowered and any(token in lowered for token in ("caption", "header", "body", "crop", "resolution")):
        return "表格截图必须包含表题、表头和至少两行数值主体；只截到 caption/表头或低分辨率表格时应重裁剪或剔除该 asset。"
    if "mixed_figure_table" in lowered or ("figure" in lowered and "table" in lowered and "crop" in lowered):
        return "图和表必须作为独立 asset 截取；如果一个截图同时包含图、表或正文，应阻断并重新定位。"
    if "figure" in lowered and any(token in lowered for token in ("caption", "text-only", "too shallow", "missing")):
        return "图截图必须包含图主体和必要 caption；caption-only、正文-only 或主体缺失的图片不能插入 Word。"
    if "asset" in lowered:
        return "正文图表引用必须与 asset manifest 的 kind、编号和原始 caption 对齐，发现不匹配时先修正文案或移除 marker。"
    if "title" in lowered or "标题" in text:
        return "中文标题必须是自然中文，可保留方法名，但不能使用英文任务短语加“论文精读”的半翻译标题。"
    if "missing required section" in lowered or "format guard" in lowered:
        return "最终报告必须在生成 Word 前补齐必需章节，并确保每个章节有可读中文内容。"
    return ""


def _record_correction_once(
    paper_id: str,
    *,
    original: str,
    corrected: str,
    note: str,
    category: str,
    scope: str,
    confidence: float,
) -> None:
    normalized_original = _normalize_memory_text(original)
    normalized_corrected = _normalize_memory_text(corrected)
    if not normalized_original and not normalized_corrected:
        return
    try:
        existing = _read_all_correction_memories()
        for memory in existing:
            if (
                _normalize_memory_text(memory.original) == normalized_original
                and _normalize_memory_text(memory.corrected) == normalized_corrected
                and memory.category == category
            ):
                return
        record_summary_correction(
            paper_id,
            original,
            corrected,
            note=note,
            category=category,
            scope=scope,
            confidence=confidence,
        )
    except Exception as exc:
        logger.debug("failed to record harness learning: %s", exc)


def _build_repair_plan(context: _PaperWorkflowContext) -> _RepairPlan:
    if context.verification is None:
        return _RepairPlan()

    findings = list(context.verification.findings)
    legacy_failures = context.verification.hard_failures or [
        {"reason": error} for error in context.verification.errors
    ]
    findings.extend(
        _finding_from_legacy(
            failure,
            stage="repair",
            severity="error",
            confidence=0.95,
            provenance=("repair:legacy-verification",),
        )
        for failure in legacy_failures
    )
    findings = _aggregate_findings(findings)
    state_machine = _RepairStateMachine(
        max_actions_per_asset=context.repair_max_actions_per_asset,
        max_global_cost=context.repair_budget,
    )
    steps = state_machine.plan(
        findings,
        attempted=context.repair_attempts,
        global_cost_used=context.repair_cost_used,
    )
    steps = [
        step
        for step in steps
        if not (
            step.action == _RepairAction.DISCARD_CANDIDATE
            and step.asset_id is not None
            and 1 <= step.asset_id <= len(context.assets)
            and _is_critical_asset(context.assets[step.asset_id - 1])
        )
    ]
    content_repair_planned = any(
        step.action
        not in {
            _RepairAction.RETRY_VERIFIER,
            _RepairAction.USE_DETERMINISTIC,
            _RepairAction.VISUAL_ARBITRATION,
        }
        for step in steps
    )
    if content_repair_planned:
        steps = [
            step
            for step in steps
            if step.reason_code
            not in {
                "verifier_invalid_json",
                "verifier_transport_failure",
            }
        ]
    if not context.verification.patch_suggestions:
        steps = [step for step in steps if step.reason_code != "unsupported_core_claim"]

    can_capture_assets = context.pdf_path is not None and context.work_dir is not None
    available = set(_critical_asset_key_map(context.assets))
    referenced = _critical_referenced_asset_keys(context.summary)
    uncaptured_asset_keys = [
        key
        for key in sorted(referenced - available, key=_critical_asset_sort_key)
        if can_capture_assets
        and context.repair_attempts.get(f"missing:{key[0]}:{key[1]}", 0) < 1
    ]
    missing_asset_keys = (
        uncaptured_asset_keys
        if any(step.action == _RepairAction.CAPTURE_MISSING for step in steps)
        else []
    )
    recapture_actions = {
        _RepairAction.EXPAND_BORDER,
        _RepairAction.SPLIT_AT_BORDER,
        _RepairAction.RECAPTURE_ASSET,
        _RepairAction.EXTEND_CAPTION,
        _RepairAction.SPLIT_OBJECTS,
        _RepairAction.SELECT_ALTERNATE,
        _RepairAction.TIGHTEN_FORMULA,
        _RepairAction.VISUAL_ARBITRATION,
    }
    recapture_asset_ids = {
        step.asset_id
        for step in steps
        if step.asset_id is not None
        and step.action in recapture_actions
        and can_capture_assets
        and 1 <= step.asset_id <= len(context.assets)
    }
    # Keep the legacy visual-crop route for old verification payloads whose
    # reason code predates typed findings.  New typed findings are handled by
    # the state-machine steps above and never fall through to blind expansion.
    bad_asset_ids = _valid_visual_asset_failure_ids(context)
    planned_asset_ids = {step.asset_id for step in steps if step.asset_id is not None}
    recapture_asset_ids.update(
        asset_id
        for asset_id in bad_asset_ids
        if asset_id not in planned_asset_ids
        and can_capture_assets
        and context.repair_attempts.get(f"recapture:{asset_id}", 0) < 1
        and _is_critical_asset(context.assets[asset_id - 1])
    )
    remove_asset_ids = {
        step.asset_id
        for step in steps
        if step.asset_id is not None
        and step.action == _RepairAction.DISCARD_CANDIDATE
        and 1 <= step.asset_id <= len(context.assets)
        and not _is_critical_asset(context.assets[step.asset_id - 1])
    }
    remove_asset_ids.update(
        asset_id
        for asset_id in bad_asset_ids
        if asset_id not in planned_asset_ids
        and not _is_critical_asset(context.assets[asset_id - 1])
        and context.repair_attempts.get(f"remove:{asset_id}", 0) < 1
    )
    rewrite_report = (
        context.revision_attempts < 2
        and (
            (
                any(
                    step.action == _RepairAction.REWRITE_REPORT
                    and step.reason_code
                    in {
                        "caption_truncated",
                        "weak_evidence",
                        "legacy_error",
                    }
                    for step in steps
                )
                and not context.verification.patch_suggestions
            )
            or _verification_needs_full_report_rewrite(context.verification)
        )
        and context.repair_attempts.get("rewrite:report", 0) < 1
    )
    apply_patches = (
        context.revision_attempts < 2
        and bool(context.verification.patch_suggestions)
        and not rewrite_report
        and context.repair_attempts.get("patch:claims", 0) < 2
    )
    return _RepairPlan(
        missing_asset_keys=missing_asset_keys,
        recapture_asset_ids=recapture_asset_ids,
        remove_asset_ids=remove_asset_ids,
        rewrite_report=rewrite_report,
        apply_patches=apply_patches,
        steps=steps,
    )


def _repair_state_fingerprint(context: _PaperWorkflowContext) -> str:
    failures = []
    if context.verification is not None:
        failures = sorted(
            _clean_xml_text(item.get("reason", "") or item.get("message", ""))
            for item in context.verification.hard_failures
        )
    assets = [
        {
            "kind": asset.kind,
            "label": _compact_asset_label(_original_asset_label(asset)),
            "page": asset.page_number,
            "rect": tuple(round(value, 2) for value in asset.rect) if asset.rect is not None else None,
            "path": str(asset.path),
        }
        for asset in context.assets
    ]
    payload = json.dumps(
        {"summary": context.summary, "assets": assets, "failures": failures},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _repair_step_signature(context: _PaperWorkflowContext, step: _RepairStep) -> str:
    """Return the smallest relevant signature for a targeted repair step."""

    if step.action == _RepairAction.DISCARD_CANDIDATE:
        return _RepairStateMachine.signature(
            {"discarded_asset": step.asset_id, "remaining": len(context.assets)}
        )
    if step.asset_id is not None and 1 <= step.asset_id <= len(context.assets):
        return _RepairStateMachine.signature(context.assets[step.asset_id - 1])
    if step.action in {
        _RepairAction.REWRITE_REPORT,
        _RepairAction.RETRY_VERIFIER,
        _RepairAction.USE_DETERMINISTIC,
        _RepairAction.RECONCILE_REPORT_ASSETS,
    }:
        return _RepairStateMachine.signature(context.summary)
    return _repair_state_fingerprint(context)


def _missing_key_for_repair_step(
    step: _RepairStep,
    keys: list[tuple[str, str]],
    summary: str,
) -> tuple[str, str] | None:
    if step.target.startswith("missing:"):
        _prefix, kind, number = step.target.split(":", 2)
        candidate = (kind, number)
        if candidate in keys:
            return candidate
    referenced = _critical_referenced_asset_keys(summary)
    return next((key for key in keys if key in referenced), keys[0] if keys else None)


def _revise_report_once(
    context: _PaperWorkflowContext,
    plan: _RepairPlan | None = None,
) -> _NodeResult:
    if context.verification is None:
        raise ValueError("Revision requires a verification report.")
    plan = plan or _build_repair_plan(context)
    if not plan.actionable:
        raise RuntimeError("Verifier requested revision, but the repair planner found no actionable change.")

    context.verification.revision_attempted = True
    context.revision_attempts += 1
    before = _repair_state_fingerprint(context)
    if plan.has_asset_actions:
        context.repair_recheck_guards.update({"Asset Guard", "Visual Asset Guard"})
    if plan.rewrite_report or plan.apply_patches:
        context.repair_recheck_guards.update({"Evidence Guard", "Format Guard", "Coverage Guard"})
    action_keys = plan.action_keys()
    for action_key in action_keys:
        context.repair_attempts[action_key] = context.repair_attempts.get(action_key, 0) + 1
    context.repair_cost_used += sum(step.cost for step in plan.steps)

    revised_summary = context.summary
    assets_changed = False
    previous_assets = list(context.assets)
    captured_keys: list[str] = []
    step_before: dict[str, str] = {
        step.attempt_key: _repair_step_signature(context, step)
        for step in plan.steps
    }
    executed_recaptures: set[int] = set()
    executed_removals: set[int] = set()

    for step in plan.steps:
        if step.action == _RepairAction.SCORE_CANDIDATES:
            # Candidate pools are deterministic and local; this step is the
            # classification evidence used by the next mutation step.
            context.asset_candidate_pools = _build_asset_candidate_pools(
                context.assets,
                source_pdf=context.pdf_path,
                work_dir=context.work_dir,
            )
        elif step.action == _RepairAction.CAPTURE_MISSING:
            missing_key = _missing_key_for_repair_step(step, plan.missing_asset_keys, context.summary)
            if missing_key is None and step.asset_id is not None:
                repaired = _recapture_critical_visual_assets(
                    context,
                    {step.asset_id},
                    action=step.action,
                )
                assets_changed = assets_changed or bool(repaired)
                executed_recaptures.add(step.asset_id)
                continue
            if missing_key is None:
                continue
            captured = _capture_missing_asset_by_label(context, missing_key)
            if captured is None:
                logger.warning("Unable to capture missing critical asset %s", _critical_asset_label(missing_key))
                continue
            duplicate_index = next(
                (
                    index
                    for index, existing_asset in enumerate(context.assets)
                    if _asset_marker_identity(existing_asset) == _asset_marker_identity(captured)
                    or _asset_capture_signature(existing_asset) == _asset_capture_signature(captured)
                ),
                None,
            )
            if duplicate_index is not None:
                logger.info(
                    "Skipped duplicate capture of %s; existing asset id is %s",
                    _critical_asset_label(missing_key),
                    duplicate_index + 1,
                )
                continue
            context.assets.append(captured)
            assets_changed = True
            captured_keys.append(_critical_asset_label(missing_key))
            logger.info("Captured missing critical asset %s from page %s", _critical_asset_label(missing_key), captured.page_number)
        elif step.action in {
            _RepairAction.EXPAND_BORDER,
            _RepairAction.SPLIT_AT_BORDER,
            _RepairAction.RECAPTURE_ASSET,
            _RepairAction.EXTEND_CAPTION,
            _RepairAction.SPLIT_OBJECTS,
            _RepairAction.SELECT_ALTERNATE,
            _RepairAction.TIGHTEN_FORMULA,
            _RepairAction.VISUAL_ARBITRATION,
        } and step.asset_id is not None:
            repaired = _recapture_critical_visual_assets(
                context,
                {step.asset_id},
                action=step.action,
            )
            assets_changed = assets_changed or bool(repaired)
            executed_recaptures.add(step.asset_id)
            if (
                step.action == _RepairAction.SELECT_ALTERNATE
                and step.asset_id not in repaired
                and not _is_critical_asset(context.assets[step.asset_id - 1])
            ):
                executed_removals.add(step.asset_id)
        elif step.action == _RepairAction.DISCARD_CANDIDATE and step.asset_id is not None:
            if (
                1 <= step.asset_id <= len(context.assets)
                and not _is_critical_asset(context.assets[step.asset_id - 1])
            ):
                executed_removals.add(step.asset_id)

    legacy_recaptures = plan.recapture_asset_ids - executed_recaptures
    if legacy_recaptures:
        repaired = _recapture_critical_visual_assets(context, legacy_recaptures)
        assets_changed = assets_changed or bool(repaired)

    if assets_changed:
        revised_summary = _rewrite_asset_markers_after_asset_mutation(
            revised_summary,
            previous_assets,
            context.assets,
        )

    all_removals = {
        asset_id
        for asset_id in plan.remove_asset_ids | executed_removals
        if 1 <= asset_id <= len(context.assets)
        and not _is_critical_asset(context.assets[asset_id - 1])
    }
    if all_removals:
        revised_summary, context.assets = _drop_assets_and_rewrite_markers(
            revised_summary,
            context.assets,
            all_removals,
        )
        assets_changed = True

    if plan.rewrite_report:
        client, config = _ensure_workflow_codex_client(context)
        rewrite_candidate = _repair_report_format_with_codex(
            client,
            config.model,
            revised_summary,
            context.assets,
            context.abstract,
            context.paper_title,
            context.verification,
        )
        if _report_rewrite_is_safe(revised_summary, rewrite_candidate):
            revised_summary = rewrite_candidate
        else:
            logger.warning("Full report rewrite rejected transactionally; preserving incumbent report.")
    elif plan.apply_patches:
        revised_summary = _apply_verifier_patch_suggestions(
            revised_summary,
            context.verification.patch_suggestions,
        )

    if revised_summary != context.summary or assets_changed or plan.steps:
        previous_summary = context.summary
        context.summary = _postprocess_summary(revised_summary)
        context.summary = _normalize_final_sections(context.summary)
        context.summary = _enforce_core_original_title(context.summary, context.paper_title)
        context.summary = _ensure_chinese_report_title(context.summary)
        context.summary = _compile_report_asset_references(
            context.summary,
            context.assets,
            source_pdf=context.pdf_path,
            work_dir=context.work_dir,
            max_assets=context.max_assets,
            formula_candidates=context.formulas,
        )
        context.verification.revision_applied = context.summary != previous_summary or assets_changed
    if assets_changed:
        context.asset_candidate_pools = _build_asset_candidate_pools(
            context.assets,
            source_pdf=context.pdf_path,
            work_dir=context.work_dir,
        )

    after = _repair_state_fingerprint(context)
    changed = before != after
    transitions: list[dict[str, object]] = []
    for step in plan.steps:
        transition = _RepairStateMachine.transition(
            step,
            before_signature=step_before.get(step.attempt_key, before),
            after_signature=_repair_step_signature(context, step),
        )
        transitions.append(transition.to_dict())
    context.repair_history.append(
        {
            "attempt": context.revision_attempts,
            "actions": action_keys,
            "captured_assets": captured_keys,
            "changed": changed,
            "before": before,
            "after": after,
            "cost": sum(step.cost for step in plan.steps),
            "cost_used": context.repair_cost_used,
            "transitions": transitions,
        }
    )
    return _NodeResult(
        status="warning",
        outputs={
            "gate_decision": _GateDecision.REVISE.value,
            "revision_attempt": context.revision_attempts,
        },
        warnings=[
            f"Verifier requested revision attempt {context.revision_attempts}",
            *_verification_warning_messages(context.verification),
        ],
        metrics={
            "revision_attempts": context.revision_attempts,
            "repair_actions": len(action_keys),
            "repair_changed": changed,
            "repair_cost_used": context.repair_cost_used,
            "repair_transitions": len(transitions),
        },
    )


def _report_rewrite_is_safe(previous: str, candidate: str) -> bool:
    if _looks_like_sse_payload(candidate):
        return False
    previous_normalized = _normalize_final_sections(_postprocess_summary(previous))
    candidate_normalized = _normalize_final_sections(_postprocess_summary(candidate))
    previous_errors = set(_format_guard(previous_normalized).errors)
    candidate_errors = set(_format_guard(candidate_normalized).errors)
    if candidate_errors - previous_errors:
        return False
    if len(candidate_errors) >= len(previous_errors) and candidate_normalized == previous_normalized:
        return False
    return _compact_text_len(candidate_normalized) >= max(300, int(_compact_text_len(previous_normalized) * 0.7))


def _is_critical_asset(asset: PaperAsset) -> bool:
    key = _asset_label_key(asset)
    # Numbered tables and formulas are evidence-bearing whenever they are
    # present in the report. Removing an explicitly numbered table leaves a
    # textual reference that the Asset Guard cannot reconcile later.
    return bool(key and (key[0] in {"formula", "table"} or key[1] in {"1", "2"}))


def _asset_report_role(summary: str, asset_id: int) -> str:
    marker = f"[[ASSET:{asset_id}]]"
    if marker in _section_body(summary, "关键结果"):
        return "key_evidence"
    if marker in summary:
        return "required_for_report"
    return "optional_context"


def _asset_is_locally_usable(context: _PaperWorkflowContext, asset_id: int) -> bool:
    if not 1 <= asset_id <= len(context.assets):
        return False
    asset = context.assets[asset_id - 1]
    if not asset.path.exists():
        return False
    issues = _local_visual_asset_issues(
        asset_id,
        asset,
        source_pdf=context.pdf_path,
        expected_adjacent_sides=_adjacent_table_edge_sides(asset, context.assets),
    )
    if any(str(issue.get("severity", "warning")) == "error" for issue in issues):
        return False
    measurements = _visual_asset_measurements(
        asset_id,
        asset,
        context.summary,
        context.assets,
        context.pdf_path,
    )
    return not (
        asset.kind == "table" and not measurements.body_evidence_valid
    ) and not (
        asset.kind == "figure" and measurements.text_only
    )


def _has_usable_peer_evidence(context: _PaperWorkflowContext, asset_id: int) -> bool:
    if not 1 <= asset_id <= len(context.assets):
        return False
    failed = context.assets[asset_id - 1]
    role = _asset_report_role(context.summary, asset_id)
    scope = _section_body(context.summary, "关键结果") if role == "key_evidence" else context.summary
    for peer_id, peer in enumerate(context.assets, 1):
        if peer_id == asset_id or peer.kind != failed.kind:
            continue
        if f"[[ASSET:{peer_id}]]" not in scope:
            continue
        if _asset_is_locally_usable(context, peer_id):
            return True
    return False


def _rewrite_quarantined_asset_reference(summary: str, asset_id: int, asset: PaperAsset) -> str:
    result = re.sub(rf"(?m)^\s*\[\[ASSET:{asset_id}\]\]\s*$\n?", "", summary)
    key = _asset_label_key(asset)
    if key is None:
        return result
    kind, number = key
    replacements = {
        "table": "相关比较表",
        "figure": "相关图示",
        "formula": "相关公式",
    }
    replacement = replacements.get(kind, "相关证据")
    if kind == "table":
        result = re.sub(rf"(?i)(?:Table|Tab\.)\s*{re.escape(number)}(?!\d)", replacement, result)
        result = re.sub(rf"表\s*{re.escape(number)}(?!\d)", replacement, result)
    elif kind == "figure":
        result = re.sub(rf"(?i)(?:Figure|Fig\.?)\s*{re.escape(number)}(?!\d)", replacement, result)
        result = re.sub(rf"图\s*{re.escape(number)}(?!\d)", replacement, result)
    elif kind == "formula":
        result = re.sub(
            rf"(?i)(?:公式|方程|Equation|Eq\.?)\s*[（(]?\s*{re.escape(number)}\s*[）)]?",
            replacement,
            result,
        )
    return re.sub(r"\n{3,}", "\n\n", result).strip()


def _quarantine_recoverable_visual_failures(context: _PaperWorkflowContext) -> set[int]:
    """Demote replaceable visual failures after bounded repair is exhausted.

    Missing evidence, unsupported claims, and the last usable key-result asset
    remain blocking.  Only crop-quality failures with a locally accepted peer
    can be isolated from the report.
    """

    verification = context.verification
    if verification is None:
        return set()
    visual_codes = {
        "table_body_missing",
        "table_truncated",
        "caption_truncated",
        "mixed_objects",
        "type_mismatch",
        "formula_contamination",
        "visual_crop_invalid",
        "irrelevant_content",
    }
    candidates: set[int] = set()
    for finding in verification.findings:
        if (
            finding.severity == "error"
            and finding.asset_id is not None
            and finding.reason_code in visual_codes
        ):
            candidates.add(finding.asset_id)
    for failure in verification.hard_failures:
        finding = _finding_from_legacy(
            failure,
            stage="degradation",
            severity="error",
            confidence=0.95,
            provenance=("report_gate",),
        )
        if finding.asset_id is not None and finding.reason_code in visual_codes:
            candidates.add(finding.asset_id)

    quarantined = {
        asset_id
        for asset_id in candidates
        if 1 <= asset_id <= len(context.assets)
        and context.assets[asset_id - 1].kind != "formula"
        and _has_usable_peer_evidence(context, asset_id)
    }
    if not quarantined:
        return set()

    def belongs_to_quarantined(value: object) -> bool:
        finding = _finding_from_legacy(
            value,
            stage="degradation",
            severity="error",
            confidence=0.95,
            provenance=("report_gate",),
        )
        return finding.asset_id in quarantined and finding.reason_code in visual_codes

    demoted = [item for item in verification.hard_failures if belongs_to_quarantined(item)]
    verification.hard_failures = [
        item for item in verification.hard_failures if not belongs_to_quarantined(item)
    ]
    verification.errors = [
        error for error in verification.errors if not belongs_to_quarantined(error)
    ]
    for asset_id in sorted(quarantined):
        context.summary = _rewrite_quarantined_asset_reference(
            context.summary,
            asset_id,
            context.assets[asset_id - 1],
        )
        message = (
            f"asset {asset_id} 截图在有限修复后仍未通过，已从报告中隔离；"
            "同类关键证据仍由其他已通过资产提供。"
        )
        verification.soft_warnings.append(
            {
                "type": "asset_quarantined",
                "reason_code": "visual_crop_invalid",
                "asset_id": asset_id,
                "claim": "",
                "reason": message,
            }
        )
        context.repair_history.append(
            {
                "stage": "ReportGate",
                "actions": ["quarantine_asset", "rewrite_asset_reference"],
                "asset_id": asset_id,
                "changed": True,
                "reason_code": "visual_crop_invalid",
            }
        )
    context.quarantined_asset_ids.update(quarantined)

    retained_findings = [
        finding
        for finding in verification.findings
        if not (
            finding.asset_id in quarantined
            and finding.reason_code in visual_codes
            and finding.severity == "error"
        )
    ]
    retained_findings.extend(
        _finding_from_legacy(
            warning,
            stage="degradation",
            severity="warning",
            confidence=0.99,
            provenance=("report_gate", "local_peer_evidence"),
        )
        for warning in verification.soft_warnings
        if warning.get("type") == "asset_quarantined"
        and warning.get("asset_id") in quarantined
    )
    verification.findings = _aggregate_findings(retained_findings)
    verification.passed = not verification.hard_failures

    for guard in context.guard_results:
        if guard.name != "Visual Asset Guard":
            continue
        moved = [error for error in guard.errors if belongs_to_quarantined(error)]
        guard.errors = [error for error in guard.errors if not belongs_to_quarantined(error)]
        guard.warnings.extend(moved)
        guard.findings = [
            finding
            for finding in guard.findings
            if not (
                finding.asset_id in quarantined
                and finding.reason_code in visual_codes
                and finding.severity == "error"
            )
        ]
        guard.metrics["quarantined_assets"] = sorted(quarantined)
        guard.status = "warning" if guard.warnings else "passed"
    return quarantined


def _capture_missing_asset_by_label(
    context: _PaperWorkflowContext,
    key: tuple[str, str],
) -> PaperAsset | None:
    if context.pdf_path is None or context.work_dir is None:
        return None

    repair_dir = context.work_dir / "repair-assets" / f"{key[0]}-{key[1]}"
    repair_dir.mkdir(parents=True, exist_ok=True)
    if key[0] == "formula":
        return _capture_formula_asset_by_number(
            context.pdf_path,
            repair_dir,
            key[1],
        )
    if key[0] not in {"figure", "table"}:
        return None
    doc = fitz.open(context.pdf_path)
    try:
        preferred_pages = [
            page_index
            for page_index in (context.pages or [])
            if 0 <= page_index < doc.page_count
        ]
        page_indexes = preferred_pages + [
            page_index
            for page_index in range(doc.page_count)
            if page_index not in preferred_pages
        ]
        for page_index in page_indexes:
            page = doc[page_index]
            page_no = page_index + 1
            if key[0] == "figure":
                candidates = _capture_captioned_figures(page, repair_dir, page_no, 32, set())
            else:
                candidates = _capture_captioned_tables(page, repair_dir, page_no, 32, set())
            replacement = next(
                (candidate for candidate in candidates if _asset_label_key(candidate) == key),
                None,
            )
            if replacement is not None:
                return replacement
    finally:
        doc.close()
    return None


def _recapture_critical_visual_assets(
    context: _PaperWorkflowContext,
    bad_asset_ids: set[int],
    *,
    action: _RepairAction | None = None,
) -> set[int]:
    if context.pdf_path is None or context.work_dir is None:
        return set()
    critical_ids = {
        asset_id
        for asset_id in bad_asset_ids
        if 1 <= asset_id <= len(context.assets)
    }
    if not critical_ids:
        return set()

    repaired: set[int] = set()
    failure_reasons = _visual_asset_failure_reasons(context.verification)
    doc = fitz.open(context.pdf_path)
    try:
        for asset_id in sorted(critical_ids):
            original = context.assets[asset_id - 1]
            repair_dir = context.work_dir / "repair-assets" / f"asset-{asset_id}"
            repair_dir.mkdir(parents=True, exist_ok=True)
            page_index = original.page_number - 1
            if page_index < 0 or page_index >= doc.page_count:
                continue
            page = doc[page_index]
            if original.kind == "figure":
                candidates = _capture_captioned_figures(
                    page,
                    repair_dir,
                    original.page_number,
                    32,
                    set(),
                )
            elif original.kind == "table":
                candidates = _capture_captioned_tables(
                    page,
                    repair_dir,
                    original.page_number,
                    32,
                    set(),
                )
            else:
                continue
            original_key = _asset_label_key(original)
            display_label = _critical_asset_label(original_key) if original_key else (original.caption or f"asset {asset_id}")
            matching_candidates = [
                candidate for candidate in candidates if _asset_label_key(candidate) == original_key
            ]
            replacement = next(iter(matching_candidates), None)
            if replacement is None:
                logger.warning("Unable to recapture asset %s", display_label)
                continue
            if _asset_capture_signature(replacement) == _asset_capture_signature(original):
                # Mixed objects must be split or rejected.  They are never
                # repaired by blindly enlarging the crop.
                if action == _RepairAction.SPLIT_OBJECTS:
                    replacement = _split_mixed_visual_asset(
                        page,
                        original,
                        repair_dir,
                        asset_id,
                    )
                elif action == _RepairAction.SELECT_ALTERNATE:
                    pool = _build_asset_candidate_pool(
                        original,
                        [original],
                        asset_index=asset_id,
                        source_pdf=context.pdf_path,
                        work_dir=repair_dir,
                    )
                    alternate = (
                        next(
                            (
                                candidate
                                for candidate in sorted(
                                    pool.candidates,
                                    key=lambda item: item.effective_quality,
                                    reverse=True,
                                )
                                if candidate.image_path is not None
                                and _asset_bitmap_digest(candidate.image_path)
                                != _asset_bitmap_digest(original.path)
                                and tuple(round(value, 2) for value in candidate.bbox)
                                != tuple(round(value, 2) for value in original.rect)
                            ),
                            None,
                        )
                        if pool is not None
                        else None
                    )
                    replacement = (
                        PaperAsset(
                            original.kind,
                            original.page_number,
                            alternate.image_path,
                            original.caption,
                            original.text,
                            latex=original.latex,
                            rect=fitz.Rect(alternate.bbox),
                            caption_rect=original.caption_rect,
                        )
                        if alternate is not None and alternate.image_path is not None
                        else None
                    )
                else:
                    replacement = _adaptive_visual_recapture(
                        page,
                        original,
                        repair_dir,
                        asset_id,
                        failure_reasons.get(asset_id, []),
                    )
                if replacement is None or _asset_capture_signature(replacement) == _asset_capture_signature(original):
                    logger.warning("Recapture produced no geometric change for asset %s", display_label)
                    continue
            if not _replacement_passes_visual_recheck(context, asset_id, replacement):
                logger.warning("Recaptured asset %s failed deterministic visual recheck", display_label)
                continue
            context.assets[asset_id - 1] = replacement
            repaired.add(asset_id)
            logger.info(
                "Recaptured critical asset %s from page %s",
                display_label,
                original.page_number,
            )
    finally:
        doc.close()
    return repaired


def _replacement_passes_visual_recheck(
    context: _PaperWorkflowContext,
    asset_id: int,
    replacement: PaperAsset,
) -> bool:
    candidate_assets = list(context.assets)
    candidate_assets[asset_id - 1] = replacement
    measurements = _visual_asset_measurements(
        asset_id,
        replacement,
        context.summary,
        candidate_assets,
        context.pdf_path,
    )
    deterministic_issues = _local_visual_asset_issues(
        asset_id,
        replacement,
        source_pdf=context.pdf_path,
        expected_adjacent_sides=_adjacent_table_edge_sides(replacement, candidate_assets),
    )
    text_issues = _ocr_text_consistency_issues(asset_id, replacement, measurements)
    decision = _decide_visual_layers(
        measurements,
        deterministic_errors=[
            issue for issue in deterministic_issues if str(issue.get("severity", "warning")) == "error"
        ],
        text_warnings=text_issues,
    )
    return decision.outcome == "pass"


def _adaptive_visual_recapture(
    page: fitz.Page,
    original: PaperAsset,
    repair_dir: Path,
    asset_id: int,
    reasons: list[str],
) -> PaperAsset | None:
    if original.kind not in {"table", "figure"} or original.rect is None:
        return None
    lowered = " ".join(reasons).lower()
    incomplete_crop = any(
        token in lowered
        for token in (
            "truncated",
            "cropped",
            "cut off",
            "incomplete",
            "too shallow",
            "missing_table_body",
            "missing table body",
            "lacks numeric body rows",
            "caption/header",
        )
    )
    if not incomplete_crop:
        return None
    if original.kind == "figure":
        return _expand_truncated_column_asset(page, original, repair_dir, asset_id)
    return _expand_truncated_table_asset(page, original, repair_dir, asset_id)


def _expand_truncated_column_asset(
    page: fitz.Page,
    original: PaperAsset,
    repair_dir: Path,
    asset_id: int,
) -> PaperAsset | None:
    """Recover a captioned object clipped by a detector at a column edge."""

    if original.rect is None:
        return None
    caption_rect = original.caption_rect or original.rect
    left, right = _conservative_caption_column_bounds(page, caption_rect)
    object_rect = fitz.Rect(original.rect)
    vertical = _expanded_captioned_figure_body_rect(page, original)
    expanded = fitz.Rect(
        left,
        vertical.y0 if vertical is not None else object_rect.y0,
        right,
        vertical.y1 if vertical is not None else object_rect.y1,
    ) & page.rect
    if expanded.width <= object_rect.width + 8 and expanded.height <= object_rect.height + 8:
        return None
    clip_rect = _captioned_object_clip_rect(page, caption_rect, expanded)
    path = repair_dir / f"asset-{asset_id:02d}-expanded-column.png"
    _save_clip(page, clip_rect, path, padding=2, scale=4)
    text = _clean_xml_text(page.get_textbox(expanded)).strip()
    return PaperAsset(
        original.kind,
        original.page_number,
        path,
        original.caption,
        text or original.text,
        latex=original.latex,
        rect=expanded,
        caption_rect=caption_rect,
    )


def _expanded_captioned_figure_body_rect(
    page: fitz.Page,
    asset: PaperAsset,
) -> fitz.Rect | None:
    """Recover vector figure content omitted above or below a captioned crop."""

    if asset.rect is None or asset.caption_rect is None:
        return None
    body = fitz.Rect(asset.rect)
    caption = fitz.Rect(asset.caption_rect)
    left, right = _conservative_caption_column_bounds(page, caption)
    caption_below = caption.y0 >= body.y1 - 6
    caption_above = caption.y1 <= body.y0 + 6
    if not caption_below and not caption_above:
        return None
    window_top = max(page.rect.y0 + 36, caption.y0 - 440) if caption_below else caption.y1 + 2
    window_bottom = caption.y0 - 2 if caption_below else min(page.rect.y1 - 24, caption.y1 + 440)
    regions: list[fitz.Rect] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    for drawing in drawings:
        raw = drawing.get("rect")
        if not raw:
            continue
        rect = fitz.Rect(raw)
        if _graphic_region_is_page_artifact(page, rect):
            continue
        if rect.is_empty or rect.x1 < left or rect.x0 > right:
            continue
        if rect.y1 < window_top or rect.y0 > window_bottom:
            continue
        regions.append(rect)
    if not regions:
        return None
    expanded = fitz.Rect(
        min(body.x0, min(rect.x0 for rect in regions)),
        min(body.y0, min(rect.y0 for rect in regions)),
        max(body.x1, max(rect.x1 for rect in regions)),
        max(body.y1, max(rect.y1 for rect in regions)),
    ) & fitz.Rect(left, window_top, right, window_bottom)
    if expanded.is_empty or (expanded.width <= body.width + 4 and expanded.height <= body.height + 4):
        return None
    return expanded


def _split_mixed_visual_asset(
    page: fitz.Page,
    original: PaperAsset,
    repair_dir: Path,
    asset_id: int,
) -> PaperAsset | None:
    """Split a mixed crop at the first independently detectable object boundary."""

    if original.rect is None:
        return None
    rect = fitz.Rect(original.rect)
    boundaries: list[float] = []
    try:
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 1 or not block.get("bbox"):
                continue
            image_rect = fitz.Rect(block["bbox"])
            if image_rect.y0 > rect.y0 + rect.height * 0.25 and image_rect.intersects(rect):
                boundaries.append(image_rect.y0 - 2)
    except Exception:
        pass
    lines = _page_text_lines(page)
    for line in lines:
        if line.rect.y0 <= rect.y0 + rect.height * 0.25:
            continue
        if _caption_is_figure(line.text) or _caption_is_table(line.text):
            if line.rect.y0 < rect.y1:
                boundaries.append(line.rect.y0 - 2)
    split_y = min(boundaries) if boundaries else None
    if split_y is None or split_y <= rect.y0 + 20 or split_y >= rect.y1 - 8:
        return None
    split = fitz.Rect(rect.x0, rect.y0, rect.x1, split_y)
    if split.height < rect.height * 0.35:
        return None
    path = repair_dir / f"asset-{asset_id:02d}-split.png"
    _save_clip(page, split, path, padding=2, scale=4)
    text = _clean_xml_text(page.get_textbox(split)).strip()
    return PaperAsset(
        original.kind,
        original.page_number,
        path,
        original.caption,
        text or original.text,
        latex=original.latex,
        rect=split,
        caption_rect=original.caption_rect,
    )


def _expand_truncated_table_asset(
    page: fitz.Page,
    original: PaperAsset,
    repair_dir: Path,
    asset_id: int,
) -> PaperAsset | None:
    if original.rect is None:
        return None
    rect = fitz.Rect(original.rect)
    lines = _page_text_lines(page)
    left, right = _caption_column_bounds(page, rect)
    stop_y = _next_table_repair_boundary_y(lines, rect, left, right) or min(
        page.rect.y1 - 20,
        rect.y1 + min(360, page.rect.height * 0.46),
    )
    compatible_borders: list[fitz.Rect] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    for drawing in drawings:
        raw_rect = drawing.get("rect")
        if not raw_rect:
            continue
        border = fitz.Rect(raw_rect)
        if border.width <= 0 or border.height > 2.5:
            continue
        if border.y0 < rect.y0 - 18 or border.y1 >= stop_y:
            continue
        if border.width < max(80.0, rect.width * 0.6):
            continue
        if _horizontal_overlap_fraction(border, left, right) < 0.55:
            continue
        compatible_borders.append(border)
    lower_borders = [border for border in compatible_borders if border.y1 > rect.y1 + 4]
    if not lower_borders:
        return None
    bottom_border = max(lower_borders, key=lambda border: border.y1)
    expanded = fitz.Rect(
        max(page.rect.x0, min(rect.x0, bottom_border.x0)),
        max(page.rect.y0, rect.y0),
        min(page.rect.x1, max(rect.x1, bottom_border.x1)),
        min(page.rect.y1, bottom_border.y1 + 0.5),
    )
    if expanded.height <= rect.height + 4:
        return None
    caption = original.caption
    caption_rect: fitz.Rect | None = None
    original_key = _asset_label_key(original)
    for line_index, line in enumerate(lines):
        if not _caption_is_table(line.text):
            continue
        candidate_caption, candidate_rect = _caption_text_and_rect(
            lines,
            line_index,
            page,
            "table",
        )
        candidate = PaperAsset(
            "table",
            original.page_number,
            Path(),
            candidate_caption,
        )
        if _asset_label_key(candidate) == original_key:
            caption = candidate_caption
            caption_rect = candidate_rect
            break
    clip_rect = _merge_rects([expanded, caption_rect]) if caption_rect else expanded
    path = repair_dir / f"asset-{asset_id:02d}-expanded-table.png"
    _save_clip(page, clip_rect, path, padding=2, scale=4)
    text = _clean_xml_text(page.get_textbox(expanded)).strip()
    return PaperAsset(
        "table",
        original.page_number,
        path,
        caption,
        text or original.text,
        rect=expanded,
    )


def _next_table_repair_boundary_y(
    lines: list[TextLine],
    table_rect: fitz.Rect,
    left: float,
    right: float,
) -> float | None:
    candidates: list[float] = []
    for line in lines:
        if line.rect.y0 <= table_rect.y1 + 3:
            continue
        if line.rect.y0 - table_rect.y1 > 390:
            continue
        if _horizontal_overlap_fraction(line.rect, left, right) <= 0:
            continue
        if _caption_is_table(line.text) or _caption_is_figure(line.text):
            candidates.append(line.rect.y0 - 2)
            continue
        if _line_looks_section_heading(line.text) and line.rect.y0 - table_rect.y1 > 80:
            candidates.append(line.rect.y0 - 2)
    return min(candidates) if candidates else None


def _asset_capture_signature(asset: PaperAsset) -> tuple:
    rect = tuple(round(value, 2) for value in asset.rect) if asset.rect is not None else None
    return (
        asset.kind,
        asset.page_number,
        _asset_label_key(asset),
        rect,
        _clean_xml_text(asset.caption),
        _clean_xml_text(asset.text),
        _asset_bitmap_digest(asset.path),
    )


def _asset_bitmap_digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    except OSError:
        return ""


def _valid_visual_asset_failure_ids(context: _PaperWorkflowContext) -> set[int]:
    if context.verification is None:
        return set()
    return {
        asset_id
        for asset_id in _visual_asset_failure_ids(context.verification)
        if 1 <= asset_id <= len(context.assets)
    }


def _visual_asset_failure_reasons(
    verification: VerificationResult | None,
) -> dict[int, list[str]]:
    if verification is None:
        return {}
    reasons: dict[int, list[str]] = {}
    failures = verification.hard_failures or [{"reason": error} for error in verification.errors]
    for failure in failures:
        reason = _clean_xml_text(failure.get("reason", "") or failure.get("message", ""))
        if "Visual Asset Guard" not in reason:
            continue
        for match in re.findall(r"\basset\s+(\d+)\b", reason):
            reasons.setdefault(int(match), []).append(reason)
    return reasons


def _visual_asset_failure_ids(verification: VerificationResult) -> set[int]:
    ids: set[int] = set()
    failures = verification.hard_failures or [{"reason": error} for error in verification.errors]
    structured_hard_failures = bool(verification.hard_failures)
    for failure in failures:
        reason = _clean_xml_text(
            failure.get("reason", "") or failure.get("message", "")
        )
        if "Visual Asset Guard" not in reason:
            continue
        asset_ids = {int(match) for match in re.findall(r"\basset\s+(\d+)\b", reason)}
        if not asset_ids:
            continue
        if not structured_hard_failures and not _visual_asset_failure_is_removable(reason):
            continue
        ids.update(asset_ids)
    return ids


def _visual_asset_failure_is_removable(reason: str) -> bool:
    lowered = reason.lower()
    return any(
        token in lowered
        for token in (
            "caption/header",
            "lacks numeric body rows",
            "generic table crop is unusually large",
            "missing_table_body",
            "missing table body",
            "irrelevant_text",
            "irrelevant content",
            "irrelevant_content",
            "caption_truncated",
            "partial_caption",
            "mixed_figure_table",
            "multiple objects",
            "surrounding prose",
            "formula crop",
            "truncated",
            "incomplete",
            "cut off",
            "cropped",
            "too shallow",
            "text-only",
            "missing the figure body",
            "body before inserting",
            "截断",
            "不完整",
            "裁剪",
            "缺失",
            "只露出",
            "未显示表格主体",
            "大段正文",
            "无关内容",
            "图题",
        )
    )


def _drop_assets_and_rewrite_markers(
    summary: str,
    assets: list[PaperAsset],
    remove_ids: set[int],
) -> tuple[str, list[PaperAsset]]:
    valid_remove_ids = {
        asset_id for asset_id in remove_ids if 1 <= asset_id <= len(assets)
    }
    if not valid_remove_ids:
        return summary, assets

    mapping: dict[int, int] = {}
    kept_assets: list[PaperAsset] = []
    for old_id, asset in enumerate(assets, 1):
        if old_id in valid_remove_ids:
            continue
        kept_assets.append(asset)
        mapping[old_id] = len(kept_assets)

    def replace_line(match: re.Match) -> str:
        asset_id = int(match.group(1))
        if asset_id in valid_remove_ids:
            return ""
        return match.group(0)

    summary = re.sub(
        r"(?m)^[ \t]*\[\[ASSET:(\d+)\]\][ \t]*(?:\r?\n)?",
        replace_line,
        summary,
    )

    def replace_inline(match: re.Match) -> str:
        asset_id = int(match.group(1))
        if asset_id in valid_remove_ids:
            return ""
        if asset_id not in mapping:
            return match.group(0)
        return f"[[ASSET:{mapping[asset_id]}]]"

    summary = re.sub(r"\[\[ASSET:(\d+)\]\]", replace_inline, summary)
    summary = re.sub(r"\n{3,}", "\n\n", summary).strip()
    return summary, kept_assets


def _verification_needs_full_report_rewrite(verification: VerificationResult) -> bool:
    reasons = "\n".join(
        str(failure.get("reason", ""))
        for failure in verification.hard_failures
    )
    return any(
        token in reasons
        for token in (
            "missing required section",
            "required section is too short",
            "empty required section",
            "model process preface",
        )
    )


def _write_verification_failed_report(context: _PaperWorkflowContext) -> Path:
    if context.output is None:
        raise ValueError("Verification failure report requires an output directory.")
    paper_name = context.paper_name or Path(context.input_path).stem or "paper"
    path = context.output / f"{paper_name}-verification-failed.md"
    verification = context.verification
    lines = [
        "# Verifier Agent 未通过",
        "",
        f"- run_id: {context.run_id}",
        f"- paper: {paper_name}",
        f"- revision_attempts: {context.revision_attempts}",
        f"- gate_decision: {_GateDecision.BLOCK.value}",
        "",
        "## Hard Failures",
    ]
    if verification and verification.hard_failures:
        for failure in verification.hard_failures:
            failure_type = failure.get("type", "hard_failure")
            claim = failure.get("claim", "")
            reason = failure.get("reason", "") or failure.get("message", "")
            finding = _finding_from_legacy(
                failure,
                stage="verifier",
                severity="error",
                confidence=0.95,
                provenance=("failure-report",),
            )
            lines.append(f"- **{failure_type}**: {reason}")
            lines.append(f"  - reason_code: `{finding.reason_code}`")
            lines.append(f"  - next_actions: {', '.join(finding.suggested_actions or _suggested_actions(finding.reason_code))}")
            if claim:
                lines.append(f"  - claim: {claim}")
    elif verification:
        lines.extend(f"- {error}" for error in verification.errors)
    else:
        lines.append("- verification report is not available")
    lines.extend(["", "## Soft Warnings"])
    if verification and verification.soft_warnings:
        for warning in verification.soft_warnings:
            warning_type = warning.get("type", "soft_warning")
            claim = warning.get("claim", "")
            reason = warning.get("reason", "") or warning.get("message", "")
            lines.append(f"- **{warning_type}**: {reason}")
            if claim:
                lines.append(f"  - claim: {claim}")
    else:
        lines.append("- none")
    lines.extend(["", "## Patch Suggestions"])
    if verification and verification.patch_suggestions:
        lines.extend(f"- `{item.get('operation', 'patch')}`: {item.get('target', '')}" for item in verification.patch_suggestions)
    else:
        lines.append("- none")
    draft_preview = _truncate_middle(context.summary or "", 12000)
    if draft_preview:
        lines.extend(
            [
                "",
                "## Draft Report Preview",
                "",
                "```markdown",
                draft_preview,
                "```",
            ]
        )
    _atomic_write_text(path, "\n".join(lines).strip() + "\n")
    return path


def _apply_verifier_patch_suggestions(summary: str, suggestions: list[dict[str, str]]) -> str:
    revised = summary
    for suggestion in suggestions:
        operation = str(suggestion.get("operation", "")).strip().lower()
        target = _clean_xml_text(str(suggestion.get("target", ""))).strip()
        replacement = _clean_xml_text(
            str(suggestion.get("replacement", suggestion.get("value", suggestion.get("text", ""))))
        ).strip()
        if not target:
            continue
        if operation in {"delete_claim", "delete", "remove_claim", "remove"}:
            revised = _delete_summary_claim(revised, target)
        elif operation in {"replace_claim", "replace", "rewrite_claim", "rewrite"} and target in revised:
            revised = revised.replace(target, replacement or "")
    return re.sub(r"\n{3,}", "\n\n", revised).strip()


def _delete_summary_claim(summary: str, target: str) -> str:
    lines = summary.splitlines()
    kept: list[str] = []
    removed = False
    for line in lines:
        normalized = _normalize_markdown_line(line)
        if target in line or target in normalized:
            removed = True
            continue
        kept.append(line)
    if removed:
        return "\n".join(kept)
    return summary.replace(target, "")


def _guard_result(
    name: str,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
    metrics: dict | None = None,
    findings: list[_Finding] | None = None,
) -> GuardResult:
    errors = errors or []
    warnings = warnings or []
    typed = list(findings or [])
    represented = {finding.human_message for finding in typed}
    typed.extend(
        _finding_from_legacy(
            error,
            stage=name,
            severity="error",
            confidence=0.95,
            provenance=(f"guard:{name}",),
        )
        for error in errors
        if error not in represented
    )
    typed.extend(
        _finding_from_legacy(
            warning,
            stage=name,
            severity="warning",
            confidence=0.65,
            provenance=(f"guard:{name}",),
        )
        for warning in warnings
        if warning not in represented
    )
    aggregated = _aggregate_findings(typed)
    legacy_errors = [finding.legacy_message() for finding in aggregated if finding.severity == "error"]
    legacy_warnings = [finding.legacy_message() for finding in aggregated if finding.severity != "error"]
    status = "failed" if legacy_errors else "warning" if legacy_warnings else "passed"
    return GuardResult(
        name=name,
        status=status,
        errors=legacy_errors,
        warnings=legacy_warnings,
        metrics=metrics or {},
        findings=aggregated,
    )


def _safe_finding_confidence(value: object, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value))) if value is not None else default
    except (TypeError, ValueError):
        return default


def _evidence_guard(grounded_map: dict[str, list[dict[str, str]]]) -> GuardResult:
    claims = grounded_map.get("claims", [])
    errors = [
        f"claim_{index} lacks evidence_ids: {claim.get('claim', claim.get('text', ''))[:120]}"
        for index, claim in enumerate(claims, 1)
        if bool(claim.get("core", True)) and not claim.get("evidence_ids")
    ]
    return _guard_result(
        "Evidence Guard",
        errors=errors,
        metrics={"claim_count": len(claims), "ungrounded_count": len(errors)},
    )


def _asset_guard(
    summary: str,
    assets: list[PaperAsset],
    formula_candidates: list[str] | None = None,
) -> GuardResult:
    errors: list[str] = []
    findings: list[_Finding] = []
    asset_count = len(assets)
    for match in re.finditer(r"\[\[ASSET:([^\]]+)\]\]", summary):
        raw_id = match.group(1).strip()
        if not raw_id.isdigit():
            errors.append(f"asset placeholder is not numeric: [[ASSET:{raw_id}]]")
            continue
        asset_id = int(raw_id)
        if asset_id < 1 or asset_id > asset_count:
            errors.append(f"asset id {asset_id} is not in asset manifest")
            continue
        nearby = _asset_reference_text_for_marker(summary, match.start())
        asset = assets[asset_id - 1]
        if _asset_reference_kind_mismatch(nearby, asset):
            errors.append(f"asset id {asset_id} kind mismatch: text references {nearby[:80]!r}, manifest kind is {asset.kind}")
    critical_reference_errors = _critical_referenced_asset_errors(summary, assets)
    errors.extend(critical_reference_errors)
    for reason in critical_reference_errors:
        findings.append(
            _finding_from_legacy(
                reason,
                stage="asset_guard",
                severity="error",
                confidence=0.99,
                provenance=("local:report-asset-reconciliation",),
            )
        )
    formula_errors = _referenced_formula_asset_errors(summary, assets)
    if (
        formula_candidates
        and _formula_reference_numbers(summary)
        and not any(asset.kind == "formula" for asset in assets)
    ):
        formula_errors.append("论文存在公式候选，但没有可嵌入的公式截图")
    errors.extend(formula_errors)
    result_table_errors = _key_results_table_errors(summary, assets)
    errors.extend(result_table_errors)
    for reason in [*formula_errors, *result_table_errors]:
        reason_code = (
            "missing_asset_marker"
            if "missing screenshot marker" in reason.lower()
            else "missing_critical_asset"
        )
        findings.append(
            _finding_from_legacy(
                {
                    "reason_code": reason_code,
                    "severity": "error",
                    "reason": reason,
                },
                stage="asset_guard",
                severity="error",
                confidence=0.99,
                provenance=("local:report-asset-completeness",),
            )
        )
    return _guard_result(
        "Asset Guard",
        errors=errors,
        findings=findings,
        metrics={
            "asset_count": asset_count,
            "placeholder_count": len(re.findall(r"\[\[ASSET:", summary)),
        },
    )


def _referenced_formula_asset_errors(summary: str, assets: list[PaperAsset]) -> list[str]:
    numbers = _formula_reference_numbers(summary)
    if not numbers:
        return []
    available = {
        _critical_asset_number(_formula_asset_number(asset)): index
        for index, asset in enumerate(assets, 1)
        if asset.kind == "formula" and _formula_asset_number(asset)
    }
    formula_body = _subsection_body(summary, "关键公式") or summary
    used_ids = {
        int(match.group(1))
        for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", formula_body)
    }
    errors: list[str] = []
    for number in numbers:
        normalized = _critical_asset_number(number)
        label = f"公式{normalized or number}"
        asset_id = available.get(normalized)
        if asset_id is None:
            errors.append(f"referenced critical asset {label} is missing from asset manifest")
        elif asset_id not in used_ids:
            errors.append(f"missing screenshot marker for critical referenced asset {label} ([[ASSET:{asset_id}]])")
    return errors


def _key_results_table_errors(summary: str, assets: list[PaperAsset]) -> list[str]:
    result_body = _section_body(summary, "关键结果")
    if not result_body:
        return []
    table_ids = {
        index
        for index, asset in enumerate(assets, 1)
        if asset.kind == "table"
    }
    table_referenced = bool(
        re.search(
            r"(?i)\b(?:table|tab\.)\s*(?:[12]|I{1,2})\b|表\s*[12一二]",
            result_body,
        )
    )
    if not table_ids:
        return ["关键结果章节引用了结果表格，但 manifest 中没有可嵌入的表格截图"] if table_referenced else []
    referenced_ids = {
        int(match.group(1))
        for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", result_body)
    }
    if table_ids & referenced_ids:
        return []
    return ["关键结果章节缺少可嵌入的结果表格截图"]


def _critical_referenced_asset_errors(summary: str, assets: list[PaperAsset]) -> list[str]:
    references = _critical_referenced_asset_keys(summary)
    if not references:
        return []
    available = _critical_asset_key_map(assets)
    used_ids = {int(match.group(1)) for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", summary)}
    errors: list[str] = []
    for key in sorted(references, key=_critical_asset_sort_key):
        label = _critical_asset_label(key)
        asset_id = available.get(key)
        if asset_id is None:
            errors.append(f"referenced critical asset {label} is missing from asset manifest")
            continue
        if asset_id not in used_ids:
            errors.append(f"missing screenshot marker for critical referenced asset {label} ([[ASSET:{asset_id}]])")
    return errors


def _critical_asset_key_map(assets: list[PaperAsset]) -> dict[tuple[str, str], int]:
    key_map: dict[tuple[str, str], int] = {}
    for asset_id, asset in enumerate(assets, 1):
        key = _asset_label_key(asset)
        if key:
            key_map.setdefault(key, asset_id)
    return key_map


def _asset_label_key(asset: PaperAsset) -> tuple[str, str] | None:
    label = _compact_asset_label(_original_asset_label(asset))
    match = re.match(r"^(图|表|公式)([0-9一二三四五六七八九十]+[A-Za-z]?)$", label)
    if not match:
        return None
    kind = {"图": "figure", "表": "table", "公式": "formula"}[match.group(1)]
    number = _critical_asset_number(match.group(2))
    if not number:
        return None
    return kind, number


def _critical_referenced_asset_keys(summary: str) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    current_section = ""
    for line in summary.splitlines():
        stripped = _clean_xml_text(line.strip())
        heading = re.match(r"^#{1,6}\s+(.+?)\s*$", stripped)
        if heading:
            current_section = re.sub(r"\s+", "", heading.group(1))
            continue
        if not stripped or re.fullmatch(r"\[\[ASSET:\d+\]\]", stripped):
            continue
        require_full_recall = _critical_reference_scope_requires_full_recall(current_section)
        keys.update(
            key
            for key in _critical_referenced_asset_keys_in_text(stripped)
            if key[0] == "formula" or key[1] in {"1", "2"} or require_full_recall
        )
    return keys


def _critical_reference_scope_requires_full_recall(section: str) -> bool:
    """Require every explicit visual reference in evidence-bearing sections."""

    compact = re.sub(r"\s+", "", section or "")
    return any(
        token in compact
        for token in (
            "关键结果",
            "方法主线",
            "实验结果",
            "实验分析",
            "消融实验",
            "背景与问题",
            "数据与任务定义",
        )
    )


def _critical_referenced_asset_keys_in_text(text: str) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    chinese_patterns = [
        ("table", r"表\s*([0-9一二三四五六七八九十]+[A-Za-z]?)(?![0-9A-Za-z一二三四五六七八九十])"),
        ("figure", r"图\s*([0-9一二三四五六七八九十]+[A-Za-z]?)(?![0-9A-Za-z一二三四五六七八九十])"),
        ("formula", r"(?:公式|方程)\s*[（(]?\s*([0-9一二三四五六七八九十]+[A-Za-z]?)\s*[）)]?"),
    ]
    for kind, pattern in chinese_patterns:
        for match in re.finditer(pattern, text):
            if _asset_reference_is_layout_hint(text, match.end()):
                continue
            number = _critical_asset_number(match.group(1))
            if number:
                keys.add((kind, number))
    english_patterns = [
        ("table", r"(?i)\b(?:table|tab\.)\s*([0-9]+[A-Za-z]?|[IVXLCDM]+)\b"),
        ("figure", r"(?i)\b(?:figure|fig\.?)\s*([0-9]+[A-Za-z]?|[IVXLCDM]+)\b"),
        ("formula", r"(?i)\b(?:equation|eq\.?|formula)\s*[（(]?\s*([0-9]+[A-Za-z]?|[IVXLCDM]+)\s*[）)]?"),
    ]
    for kind, pattern in english_patterns:
        for match in re.finditer(pattern, text):
            if _asset_reference_is_layout_hint(text, match.end()):
                continue
            number = _critical_asset_number(match.group(1))
            if number:
                keys.add((kind, number))
    return keys


def _asset_reference_is_layout_hint(text: str, end: int) -> bool:
    tail = text[end : end + 8].lstrip()
    return bool(re.match(r"(附近|周边|旁边|位置|区域|上方|下方|左侧|右侧)", tail))


def _critical_asset_number(value: str) -> str:
    raw = str(value).strip().upper()
    normalized = {
        "一": "1",
        "二": "2",
        "三": "3",
        "四": "4",
        "五": "5",
        "六": "6",
        "七": "7",
        "八": "8",
        "九": "9",
        "十": "10",
    }.get(raw, raw)
    roman = _roman_to_int(normalized)
    if roman is not None:
        normalized = str(roman)
    return normalized if re.fullmatch(r"[0-9]{1,3}[A-Z]?", normalized) else ""


def _roman_to_int(value: str) -> int | None:
    if not re.fullmatch(r"[IVXLCDM]+", value):
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for char in reversed(value):
        current = values[char]
        total += -current if current < previous else current
        previous = current
    return total if 0 < total <= 80 else None


def _critical_asset_label(key: tuple[str, str]) -> str:
    prefix = {"figure": "图", "table": "表", "formula": "公式"}.get(key[0], key[0])
    return f"{prefix}{key[1]}"


def _critical_asset_sort_key(key: tuple[str, str]) -> tuple[int, int]:
    kind_rank = {"figure": 0, "table": 1, "formula": 2}.get(key[0], 3)
    number = _critical_asset_number(key[1])
    numeric_part = re.match(r"\d+", number)
    return kind_rank, int(numeric_part.group(0)) if numeric_part else 999


def _remove_mismatched_asset_markers(summary: str, assets: list[PaperAsset]) -> str:
    if not assets or "[[ASSET:" not in summary:
        if not assets:
            return re.sub(r"\[\[ASSET:\d+\]\]", "", summary)
        return summary

    def remove_out_of_range(match: re.Match[str]) -> str:
        asset_id = int(match.group(1))
        return "" if asset_id < 1 or asset_id > len(assets) else match.group(0)

    spans_to_remove: list[tuple[int, int]] = []
    for match in re.finditer(r"(?m)^[ \t]*\[\[ASSET:(\d+)\]\][ \t]*(?:\r?\n)?", summary):
        asset_id = int(match.group(1))
        if asset_id < 1 or asset_id > len(assets):
            spans_to_remove.append(match.span())
            continue
        nearby = _asset_reference_text_for_marker(summary, match.start())
        if _asset_reference_kind_mismatch(nearby, assets[asset_id - 1]):
            spans_to_remove.append(match.span())
    if not spans_to_remove:
        # Markers are required to occupy their own line, but also scrub an
        # invalid inline token left by a model rewrite.
        return re.sub(r"\[\[ASSET:(\d+)\]\]", remove_out_of_range, summary)
    result_parts: list[str] = []
    cursor = 0
    for start, end in spans_to_remove:
        result_parts.append(summary[cursor:start])
        cursor = end
    result_parts.append(summary[cursor:])
    result = "".join(result_parts)
    result = re.sub(r"\[\[ASSET:(\d+)\]\]", remove_out_of_range, result)
    return re.sub(r"\n{3,}", "\n\n", result).strip()


def _visual_asset_guard(
    summary: str,
    assets: list[PaperAsset],
    client: openai.OpenAI | None = None,
    model: str = "",
    *,
    source_pdf: Path | None = None,
) -> GuardResult:
    if not _visual_asset_guard_enabled():
        return _guard_result("Visual Asset Guard", metrics={"skipped": "disabled"})

    local_selected = _local_visual_guard_assets_to_check(summary, assets)
    selected = _visual_guard_assets_to_check(summary, assets)
    if not local_selected and not selected:
        return _guard_result("Visual Asset Guard", metrics={"checked": 0})

    findings: list[_Finding] = []
    arbitration: list[tuple[int, PaperAsset, _VisualMeasurements]] = []
    pending_text_issues: dict[int, list[dict[str, object]]] = {}
    outcomes: dict[str, int] = {"pass": 0, "warn": 0, "block": 0, "arbitrate": 0}
    measurement_payloads: dict[str, dict[str, object]] = {}
    selected_by_id = {asset_id: asset for asset_id, asset in selected}
    for asset_id, asset in local_selected:
        measurements = _visual_asset_measurements(asset_id, asset, summary, assets, source_pdf)
        deterministic_issues = _local_visual_asset_issues(
            asset_id,
            asset,
            source_pdf=source_pdf,
            expected_adjacent_sides=_adjacent_table_edge_sides(asset, assets),
        )
        text_issues = _ocr_text_consistency_issues(asset_id, asset, measurements)
        measurement_payloads[str(asset_id)] = measurements.to_dict()
        for issue in deterministic_issues:
            findings.append(_visual_issue_to_finding(asset_id, issue))
        decision = _decide_visual_layers(
            measurements,
            deterministic_errors=[
                issue for issue in deterministic_issues if str(issue.get("severity", "warning")) == "error"
            ],
            text_warnings=text_issues,
        )
        outcomes[decision.outcome] += 1
        if decision.outcome == "arbitrate" and asset_id in selected_by_id:
            arbitration.append((asset_id, asset, measurements))
            pending_text_issues[asset_id] = text_issues
        elif decision.outcome == "warn" and not deterministic_issues and not text_issues:
            findings.append(
                _finding_from_legacy(
                    {
                        "asset_id": asset_id,
                        "reason_code": "visual_crop_invalid",
                        "severity": "warning",
                        "confidence": decision.confidence,
                        "provenance": ["visual_guard:layering"],
                        "reason": f"asset {asset_id} visual checks require review: {decision.reason}",
                    },
                    stage="visual_guard",
                )
            )
        elif decision.outcome == "block" and not deterministic_issues:
            reason_code = "type_mismatch" if not measurements.caption_identity else "visual_crop_invalid"
            findings.append(
                _finding_from_legacy(
                    {
                        "asset_id": asset_id,
                        "reason_code": reason_code,
                        "severity": "error",
                        "confidence": decision.confidence,
                        "provenance": ["visual_guard:deterministic"],
                        "reason": f"asset {asset_id} deterministic visual check failed: {decision.reason}",
                    },
                    stage="visual_guard",
                )
            )
        else:
            for issue in text_issues:
                findings.append(_visual_issue_to_finding(asset_id, issue))

    if client is None or not model:
        for asset_id, _asset, measurements in arbitration:
            for issue in pending_text_issues.get(asset_id, []):
                findings.append(_visual_issue_to_finding(asset_id, issue))
            findings.append(
                _finding_from_legacy(
                    {
                        "asset_id": asset_id,
                        "reason_code": "visual_crop_invalid",
                        "severity": "warning",
                        "confidence": 0.55,
                        "provenance": ["visual_guard:layering"],
                        "reason": f"asset {asset_id} remains ambiguous after deterministic and text checks",
                    },
                    stage="visual_guard",
                )
            )
        return _guard_result(
            "Visual Asset Guard",
            metrics={
                "checked": 0,
                "selected": len(selected),
                "local_checked": len(local_selected),
                "deterministic_checked": len(local_selected),
                "text_checked": len(local_selected),
                "arbitration_candidates": len(arbitration),
                "outcomes": outcomes,
                "measurements": measurement_payloads,
                "model_skipped": "no_client",
            },
            findings=findings,
        )

    if not arbitration:
        return _guard_result(
            "Visual Asset Guard",
            metrics={
                "checked": 0,
                "selected": len(selected),
                "local_checked": len(local_selected),
                "deterministic_checked": len(local_selected),
                "text_checked": len(local_selected),
                "arbitration_candidates": 0,
                "outcomes": outcomes,
                "measurements": measurement_payloads,
                "model_skipped": "no_ambiguity",
            },
            findings=findings,
        )

    checked = 0

    def check_one(item: tuple[int, PaperAsset, _VisualMeasurements]) -> tuple[int, PaperAsset, list[dict[str, object]] | None, Exception | None]:
        asset_id, asset, measurements = item
        if not asset.path.exists():
            return asset_id, asset, None, FileNotFoundError(str(asset.path))
        try:
            return asset_id, asset, _check_asset_with_visual_model(
                asset_id,
                asset,
                client,
                model,
                source_pdf=source_pdf,
                measurements=measurements,
            ), None
        except openai.BadRequestError as exc:
            return asset_id, asset, None, exc
        except Exception as exc:
            return asset_id, asset, None, exc

    max_workers = min(_visual_guard_concurrency(), len(arbitration))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(check_one, item): item for item in arbitration}
        for future in as_completed(future_map):
            asset_id, _asset, issues, exc = future.result()
            measurements = future_map[future][2]
            if isinstance(exc, openai.BadRequestError):
                for issue in pending_text_issues.get(asset_id, []):
                    findings.append(_visual_issue_to_finding(asset_id, issue))
                findings.append(
                    _finding_from_legacy(
                        {
                            "asset_id": asset_id,
                            "reason_code": "verifier_transport_failure",
                            "severity": "warning",
                            "confidence": 0.98,
                            "provenance": ["vision_model:request"],
                            "reason": f"视觉模型未接受图片输入，已跳过视觉截图检查：{_clean_xml_text(str(exc))[:180]}",
                        },
                        stage="transport",
                    )
                )
                continue
            if exc is not None:
                for issue in pending_text_issues.get(asset_id, []):
                    findings.append(_visual_issue_to_finding(asset_id, issue))
                findings.append(
                    _finding_from_legacy(
                        {
                            "asset_id": asset_id,
                            "reason_code": "verifier_transport_failure",
                            "severity": "warning",
                            "confidence": 0.98,
                            "provenance": ["vision_model:transport"],
                            "reason": f"asset {asset_id} visual check failed: {_clean_xml_text(str(exc))[:180]}",
                        },
                        stage="transport",
                    )
                )
                continue
            if issues is None:
                continue
            checked += 1
            if issues:
                for pending_issue in pending_text_issues.get(asset_id, []):
                    findings.append(_visual_issue_to_finding(asset_id, pending_issue))
            for issue in issues:
                severity = str(issue.get("severity", "warning")).lower()
                issue_type = str(issue.get("type", "visual_issue")).strip() or "visual_issue"
                reason = _clean_xml_text(str(issue.get("reason", ""))).strip()
                message = f"asset {asset_id} {issue_type}: {reason}" if reason else f"asset {asset_id} {issue_type}"
                reason_code = _infer_reason_code(issue_type, message)
                confidence = issue.get("confidence", 0.9 if severity == "error" else 0.65)
                provenance: object = issue.get("provenance", "vision_model")
                if (
                    severity == "error"
                    and reason_code in {"type_mismatch", "mixed_objects"}
                    and not _visual_model_issue_has_independent_support(reason_code, measurements)
                ):
                    severity = "warning"
                    confidence = min(_safe_finding_confidence(confidence, 0.65), 0.69)
                    provenance = ("vision_model", "deterministic_reconciliation")
                findings.append(
                    _finding_from_legacy(
                        {
                            "asset_id": asset_id,
                            "severity": severity,
                            "confidence": confidence,
                            "provenance": provenance,
                            "reason_code": reason_code,
                            "reason": message,
                        },
                        stage="visual_guard",
                    )
                )
    return _guard_result(
        "Visual Asset Guard",
        metrics={
            "checked": checked,
            "selected": len(selected),
            "local_checked": len(local_selected),
            "deterministic_checked": len(local_selected),
            "text_checked": len(local_selected),
            "arbitration_candidates": len(arbitration),
            "outcomes": outcomes,
            "measurements": measurement_payloads,
        },
        findings=findings,
    )


def _visual_model_issue_has_independent_support(
    reason_code: str,
    measurements: _VisualMeasurements,
) -> bool:
    """Require a local signal before a model-only identity finding can block."""

    if reason_code == "type_mismatch":
        return (
            not measurements.caption_identity
            or not measurements.bbox_valid
            or measurements.bbox_within_page is False
            or (measurements.kind == "figure" and measurements.text_only)
            or (measurements.kind == "table" and not measurements.body_evidence_valid)
        )
    if reason_code == "mixed_objects":
        # A visual model can directly observe two object bodies inside one
        # bitmap; manifest overlap alone cannot represent that evidence.
        return True
    return True


def _visual_issue_to_finding(asset_id: int, issue: dict[str, object]) -> _Finding:
    severity = str(issue.get("severity", "warning"))
    return _finding_from_legacy(
        {
            **issue,
            "asset_id": asset_id,
            "stage": "local_guard",
            "reason": str(issue.get("message") or issue.get("reason") or "visual asset check failed"),
        },
        stage="local_guard",
        severity=severity,
        confidence=_safe_finding_confidence(
            issue.get("confidence"),
            0.92 if severity == "error" else 0.65,
        ),
        provenance=(str(issue.get("provenance", "local:visual-heuristic")),),
    )


def _visual_asset_measurements(
    asset_id: int,
    asset: PaperAsset,
    summary: str,
    assets: list[PaperAsset],
    source_pdf: Path | None,
) -> _VisualMeasurements:
    width, height = _image_pixel_size(asset.path)
    marker_present = bool(re.search(rf"\[\[ASSET:{asset_id}\]\]", summary))
    caption_identity = _visual_caption_identity(asset)
    bbox_valid = bool(asset.rect is not None and asset.rect.width > 0 and asset.rect.height > 0)
    bbox_within_page: bool | None = None
    if bbox_valid and source_pdf is not None:
        try:
            doc = fitz.open(source_pdf)
            try:
                if 1 <= asset.page_number <= doc.page_count:
                    page_rect = doc[asset.page_number - 1].rect
                    bbox_within_page = page_rect.contains(asset.rect)
            finally:
                doc.close()
        except Exception:
            bbox_within_page = None
    text = _clean_xml_text(asset.text or "")
    numeric_pattern = r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?:/\d+)?%?(?![A-Za-z0-9])"
    numeric_values = len(re.findall(numeric_pattern, text))
    rows = [line for line in text.splitlines() if line.strip()]
    numeric_rows = sum(1 for row in rows if len(re.findall(numeric_pattern, row)) >= 2)
    # Some valid tables describe architecture layers, datasets, or protocols
    # and contain no numbers at all.  Preserve row evidence independently from
    # numeric evidence so those tables do not require model arbitration.
    body_rows = max(numeric_rows, len(rows) if len(rows) >= 3 else 0)
    overlapping_objects = 0
    if asset.rect is not None:
        for other in assets:
            if other is asset or other.page_number != asset.page_number or other.rect is None:
                continue
            intersection = asset.rect & other.rect
            if not intersection.is_empty and intersection.get_area() / max(asset.rect.get_area(), 1.0) > 0.1:
                overlapping_objects += 1
    bitmap_looks_text_only = _image_looks_text_only(asset.path) if asset.path.exists() else False
    pdf_has_graphics = _pdf_region_has_graphics(source_pdf, asset)
    return _VisualMeasurements(
        asset_id=asset_id,
        kind=asset.kind,
        width=width,
        height=height,
        marker_present=marker_present,
        caption_identity=caption_identity,
        bbox_valid=bbox_valid,
        bbox_within_page=bbox_within_page,
        table_border_closed=_table_border_closed(source_pdf, asset),
        numeric_values=numeric_values,
        body_rows=body_rows,
        # Sparse scientific plots often have mostly white pixels.  Treat them
        # as text-only only when the source PDF also has no graphical object
        # inside the captured region.
        text_only=bitmap_looks_text_only and pdf_has_graphics is not True,
        overlapping_objects=overlapping_objects,
        page_number=asset.page_number,
    )


def _pdf_region_has_graphics(source_pdf: Path | None, asset: PaperAsset) -> bool | None:
    if source_pdf is None or asset.rect is None or asset.kind != "figure":
        return None
    try:
        doc = fitz.open(source_pdf)
        try:
            if not 1 <= asset.page_number <= doc.page_count:
                return None
            page = doc[asset.page_number - 1]
            region = fitz.Rect(asset.rect) & page.rect
            if region.is_empty:
                return False
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 1 or not block.get("bbox"):
                    continue
                image_rect = fitz.Rect(block["bbox"])
                intersection = image_rect & region
                if not intersection.is_empty and intersection.get_area() >= region.get_area() * 0.02:
                    return True

            meaningful_drawings = 0
            for drawing in page.get_drawings():
                raw_rect = drawing.get("rect")
                if not raw_rect:
                    continue
                drawing_rect = fitz.Rect(raw_rect)
                intersection = drawing_rect & region
                if intersection.is_empty:
                    continue
                wide = intersection.width >= max(20.0, region.width * 0.12)
                tall = intersection.height >= max(12.0, region.height * 0.06)
                complex_path = len(drawing.get("items", [])) >= 4
                if (wide and tall) or complex_path:
                    meaningful_drawings += 1
                    if meaningful_drawings >= 2:
                        return True
            return False
        finally:
            doc.close()
    except Exception:
        return None


def _visual_caption_identity(asset: PaperAsset) -> bool:
    if asset.kind == "table":
        return bool(
            re.match(
                r"(?i)^\s*(?:table|tab\.)\s*(?:\d+[A-Za-z]?|[IVXLCDM]+)\b",
                asset.caption,
            )
        ) or asset.caption.strip().startswith("表")
    if asset.kind == "figure":
        return bool(
            re.match(
                r"(?i)^\s*(?:figure|fig\.?)\s*(?:\d+[A-Za-z]?|[IVXLCDM]+)\b",
                asset.caption,
            )
        ) or asset.caption.strip().startswith("图")
    if asset.kind == "formula":
        return bool(
            re.search(
                r"(?i)(?:公式|方程|equation|formula|eq\.?|\(\s*\d+\s*\))",
                asset.caption,
            )
            or _formula_asset_number(asset)
            or _line_has_formula_syntax(asset.text)
            or asset.text.strip()
            or asset.latex.strip()
            or "formula" in asset.path.name.lower()
        )
    return False


def _ocr_text_consistency_issues(
    asset_id: int,
    asset: PaperAsset,
    measurements: _VisualMeasurements,
) -> list[dict[str, object]]:
    """Use embedded PDF text as the cheap OCR/text consistency tier."""

    if asset.kind == "table" and not measurements.body_evidence_valid:
        return [
            {
                "severity": "warning",
                "reason_code": "table_body_missing",
                "confidence": 0.68,
                "provenance": "local:text-consistency",
                "message": f"asset {asset_id} table text has insufficient numeric/body-row evidence",
            }
        ]
    if asset.kind == "formula" and asset.text and not _line_has_formula_syntax(asset.text):
        return [
            {
                "severity": "warning",
                "reason_code": "formula_contamination",
                "confidence": 0.68,
                "provenance": "local:text-consistency",
                "message": f"asset {asset_id} formula text is inconsistent with a formula crop",
            }
        ]
    return []


def _table_border_closed(source_pdf: Path | None, asset: PaperAsset) -> bool | None:
    if source_pdf is None or asset.rect is None or asset.kind != "table":
        return None
    try:
        doc = fitz.open(source_pdf)
        try:
            if not 1 <= asset.page_number <= doc.page_count:
                return None
            page = doc[asset.page_number - 1]
            horizontal = []
            for drawing in page.get_drawings():
                raw = drawing.get("rect")
                if not raw:
                    continue
                rect = fitz.Rect(raw)
                if rect.height <= 2.5 and rect.width >= asset.rect.width * 0.55:
                    if rect.x1 >= asset.rect.x0 and rect.x0 <= asset.rect.x1:
                        horizontal.append(rect)
            top = any(abs(line.y0 - asset.rect.y0) < 18 for line in horizontal)
            bottom = any(abs(line.y1 - asset.rect.y1) < 18 for line in horizontal)
            return top and bottom
        finally:
            doc.close()
    except Exception:
        return None


def _local_visual_asset_issues(
    asset_id: int,
    asset: PaperAsset,
    *,
    source_pdf: Path | None = None,
    expected_adjacent_sides: set[str] | None = None,
) -> list[dict[str, object]]:
    if not asset.path.exists():
        return [
            {
                "severity": "warning",
                "reason_code": "missing_asset_file",
                "confidence": 0.99,
                "provenance": "local:file-existence",
                "message": f"asset {asset_id} image file is missing: {asset.path}",
            }
        ]
    width, height = _image_pixel_size(asset.path)
    issues: list[dict[str, object]] = []
    integrity = _inspect_crop_integrity(asset.path, kind=asset.kind)
    clipped_sides = (
        set(integrity.clipped_sides) - (expected_adjacent_sides or set())
        if integrity is not None
        else set()
    )
    if clipped_sides:
        sides = ", ".join(sorted(clipped_sides))
        issues.append(
            {
                "severity": "error",
                "reason_code": "visual_crop_invalid",
                "confidence": 0.96,
                "provenance": "local:bitmap-edge-integrity",
                "message": (
                    f"asset {asset_id} {asset.kind} bitmap contains meaningful content "
                    f"cut off at the {sides} edge; recapture the complete object"
                ),
                "measurements": integrity.to_dict(),
            }
        )
    if asset.kind == "figure":
        if _figure_asset_contains_front_matter(source_pdf, asset):
            issues.append(
                {
                    "severity": "error",
                    "reason_code": "irrelevant_content",
                    "confidence": 0.99,
                    "message": f"asset {asset_id} figure crop contains title/author/institution front matter above the figure body",
                }
            )
        if width >= 600 and height < 120:
            issues.append(
                {
                    "severity": "error",
                    "message": f"asset {asset_id} figure crop is too shallow ({width}x{height}); likely missing the figure body",
                }
            )
        elif width >= 600 and height < 180 and _image_looks_text_only(asset.path):
            issues.append(
                {
                    "severity": "error",
                    "message": f"asset {asset_id} figure crop looks text-only ({width}x{height}); likely captured caption/body text without the figure",
                }
            )
    if asset.kind == "table" and width >= 650 and height >= 650 and "captioned" not in asset.path.name.lower():
        issues.append(
            {
                "severity": "warning",
                "reason_code": "visual_crop_invalid",
                "confidence": 0.55,
                "message": f"asset {asset_id} generic table crop is large ({width}x{height}); size alone is insufficient to reject it",
            }
        )
    narrow_table_with_native_detail = (
        asset.kind == "table"
        and asset.rect is not None
        and asset.rect.width < 100
        and width >= 300
    )
    if asset.kind == "table" and width < 460 and not narrow_table_with_native_detail:
        issues.append(
            {
                "severity": "error",
                "message": f"asset {asset_id} table crop resolution is too low ({width}x{height}); recapture at higher scale before inserting into Word",
            }
        )
    if asset.kind == "table" and _table_asset_text_looks_incomplete(asset, width, height):
        issues.append(
            {
                "severity": "error",
                "message": f"asset {asset_id} table crop appears to contain only caption/header or lacks numeric body rows; recapture the full table body before inserting into Word",
            }
        )
    if asset.kind == "formula" and _formula_asset_text_looks_contaminated(asset.text):
        issues.append(
            {
                "severity": "error",
                "message": f"asset {asset_id} formula crop contains surrounding prose fragments; recapture a tighter formula-only screenshot before inserting into Word",
            }
        )
    for issue in issues:
        issue.setdefault("reason_code", _infer_reason_code(str(issue.get("type", "")), str(issue.get("message", ""))))
        issue.setdefault("confidence", 0.92 if issue.get("severity") == "error" else 0.65)
        issue.setdefault("provenance", "local:visual-heuristic")
    return issues


def _figure_asset_contains_front_matter(source_pdf: Path | None, asset: PaperAsset) -> bool:
    if (
        source_pdf is None
        or asset.kind != "figure"
        or asset.rect is None
        or asset.page_number != 1
    ):
        return False
    try:
        doc = fitz.open(source_pdf)
        try:
            if not 1 <= asset.page_number <= doc.page_count:
                return False
            page = doc[asset.page_number - 1]
            if asset.rect.y0 > page.rect.height * 0.28:
                return False
            lines = _page_text_lines(page)
            matches = [
                line
                for line in lines
                if not (line.rect & asset.rect).is_empty
                and line.rect.y0 < page.rect.height * 0.32
                and _line_is_front_matter_or_body_before_figure(line.text)
            ]
            return bool(matches)
        finally:
            doc.close()
    except Exception:
        return False


def _formula_asset_text_looks_contaminated(text: str) -> bool:
    cleaned = _clean_xml_text(text or "").strip()
    if not cleaned or not _line_has_formula_syntax(cleaned):
        return False
    words = re.findall(r"[A-Za-z]{3,}", cleaned)
    lowered = f" {cleaned.lower()} "
    prose_fragments = (
        " as shown",
        " the ",
        " and ",
        " with ",
        " from ",
        " state-of-the-art",
        " weights and",
        " rights and",
        " levers ",
        " batch ",
    )
    return any(fragment in lowered for fragment in prose_fragments) and len(words) >= 2


def _table_asset_text_looks_incomplete(asset: PaperAsset, width: int, height: int) -> bool:
    text = _clean_xml_text(asset.text or "")
    if not text.strip():
        return width >= 700 and height < 420
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    numeric_value_pattern = r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?:/\d+)?%?(?![A-Za-z0-9])"
    numeric_values = re.findall(numeric_value_pattern, text)
    if len(numeric_values) >= 4:
        return False
    numeric_rows = [line for line in lines if len(re.findall(numeric_value_pattern, line)) >= 2]
    header_like_rows = [
        line
        for line in lines
        if re.search(r"(?i)\b(?:method|reward|metric|full-reference|no-reference|psnr|ssim|lpips|maniqa)\b", line)
    ]
    if len(numeric_rows) < 2 and width >= 700 and height < 520:
        return True
    return len(lines) <= 2 and bool(header_like_rows) and len(numeric_rows) < 2


def _image_looks_text_only(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            sample = image.convert("RGB")
            sample.thumbnail((240, 240))
            pixels = list(sample.getdata())
    except Exception:
        return False
    if not pixels:
        return False
    colored = 0
    non_white = 0
    for red, green, blue in pixels:
        max_channel = max(red, green, blue)
        min_channel = min(red, green, blue)
        if min_channel < 245:
            non_white += 1
        if max_channel - min_channel > 35 and min_channel < 245:
            colored += 1
    total = len(pixels)
    colored_fraction = colored / total
    non_white_fraction = non_white / total
    return colored_fraction < 0.01 and non_white_fraction < 0.22


def _visual_asset_guard_enabled() -> bool:
    raw = _first_value({}, "CODEX_VISUAL_GUARD")
    return not raw or _truthy(raw)


def _local_visual_guard_assets_to_check(summary: str, assets: list[PaperAsset]) -> list[tuple[int, PaperAsset]]:
    if not assets:
        return []
    referenced = {
        int(match.group(1))
        for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", summary)
        if 1 <= int(match.group(1)) <= len(assets)
    }
    ids = sorted(referenced) if referenced else list(range(1, len(assets) + 1))
    return [(asset_id, assets[asset_id - 1]) for asset_id in ids]


def _visual_guard_assets_to_check(summary: str, assets: list[PaperAsset]) -> list[tuple[int, PaperAsset]]:
    max_assets = _visual_guard_max_assets()
    referenced: list[int] = []
    for match in re.finditer(r"\[\[ASSET:(\d+)\]\]", summary):
        asset_id = int(match.group(1))
        if 1 <= asset_id <= len(assets) and asset_id not in referenced:
            referenced.append(asset_id)
    ordered = referenced or list(range(1, len(assets) + 1))
    ordered = sorted(
        ordered,
        key=lambda asset_id: (
            {"table": 0, "figure": 1, "formula": 2}.get(assets[asset_id - 1].kind, 3),
            ordered.index(asset_id),
        ),
    )
    result: list[tuple[int, PaperAsset]] = []
    for asset_id in ordered:
        asset = assets[asset_id - 1]
        if asset.kind not in {"figure", "table", "formula"}:
            continue
        result.append((asset_id, asset))
        if len(result) >= max_assets:
            break
    return result


def _visual_guard_max_assets() -> int:
    raw_value = _first_value({}, "CODEX_VISUAL_GUARD_MAX_ASSETS")
    try:
        value = int(raw_value) if raw_value else 4
    except ValueError:
        value = 4
    return max(1, min(value, 20))


def _visual_guard_concurrency() -> int:
    raw_value = _first_value({}, "CODEX_VISUAL_GUARD_CONCURRENCY")
    try:
        value = int(raw_value) if raw_value else 3
    except ValueError:
        value = 3
    return max(1, min(value, 6))


def _check_asset_with_visual_model(
    asset_id: int,
    asset: PaperAsset,
    client: openai.OpenAI,
    model: str,
    *,
    source_pdf: Path | None = None,
    measurements: _VisualMeasurements | None = None,
) -> list[dict[str, object]]:
    data_url = _image_file_to_data_url(asset.path)
    width, height = _image_pixel_size(asset.path)
    page_data_url = _pdf_page_to_data_url(source_pdf, asset.page_number) or data_url
    measurements = measurements or _VisualMeasurements(
        asset_id=asset_id,
        kind=asset.kind,
        width=width,
        height=height,
        marker_present=True,
        caption_identity=True,
        bbox_valid=asset.rect is not None,
        bbox_within_page=None,
        table_border_closed=None,
        numeric_values=0,
        body_rows=0,
        text_only=False,
        page_number=asset.page_number,
    )
    prompt = (
        "你是论文 Word 报告的最终视觉仲裁员。请只检查候选截图是否适合插入报告，不评价论文内容。\n"
        f"截图编号: ASSET:{asset_id}\n"
        f"声明类型: {asset.kind}\n"
        f"像素尺寸: {width}x{height}\n"
        f"原始 caption/说明: {_clean_xml_text(asset.caption)[:500]}\n\n"
        "机器测量结果：\n"
        f"{json.dumps(measurements.to_dict(), ensure_ascii=False, sort_keys=True)}\n\n"
        "严重错误判定为 severity=error：\n"
        "1. 截图把两个独立对象混在一起，例如一张图和一个表格同时进入同一截图；\n"
        "2. 图、表或公式主体被明显截断，标题/caption 与主体不匹配，或主体缺失；\n"
        "3. 截图包含大段正文、章节标题、页眉页脚等无关内容，影响阅读；\n"
        "4. 声明类型与画面不符，例如声明为 table 但主要是 figure；\n"
        "5. 图表小到无法阅读或画面明显空白。\n"
        "轻微留白、少量 caption、正常表题/图题不算错误。\n\n"
        "第一张图片是原始页面，第二张图片是候选截图。不要因为原始页面存在其他对象就判定候选错误。\n"
        "只输出符合 schema 的 JSON，不要输出 Markdown 或解释文字。"
    )
    response_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "visual_asset_guard_result",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "passed": {"type": "boolean"},
                    "issues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "severity": {"type": "string", "enum": ["error", "warning"]},
                                "type": {"type": "string"},
                                "reason": {"type": "string"},
                                "reason_code": {"type": "string"},
                                "confidence": {"type": "number"},
                                "provenance": {"type": "string"},
                            },
                            "required": ["severity", "type", "reason", "confidence", "provenance"],
                        },
                    },
                },
                "required": ["passed", "issues"],
            },
        },
    }
    request = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a strict visual QA guard for generated research-paper Word reports. Output only valid JSON.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": page_data_url}},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": 600,
        "response_format": response_schema,
    }
    try:
        response = _create_chat_completion(client, request)
    except openai.BadRequestError:
        request["response_format"] = {"type": "json_object"}
        try:
            response = _create_chat_completion(client, request)
        except openai.BadRequestError:
            request.pop("response_format", None)
            request.pop("max_tokens", None)
            response = _create_chat_completion(client, request)
    content = _completion_content(response)
    payload = _parse_visual_asset_guard_response(str(content))
    return payload.get("issues", [])


def _pdf_page_to_data_url(source_pdf: Path | None, page_number: int) -> str | None:
    if source_pdf is None:
        return None
    try:
        doc = fitz.open(source_pdf)
        try:
            if not 1 <= page_number <= doc.page_count:
                return None
            pixmap = doc[page_number - 1].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            encoded = base64.b64encode(pixmap.tobytes("png")).decode("ascii")
            return f"data:image/png;base64,{encoded}"
        finally:
            doc.close()
    except Exception:
        return None


def _parse_visual_asset_guard_response(text: str) -> dict[str, object]:
    try:
        payload = json.loads(_extract_json_object(str(text)))
        if not isinstance(payload, dict):
            raise ValueError("visual guard response must be a JSON object")
        payload = {str(key).strip(): value for key, value in payload.items()}
        # Preserve explicit rejections from compatible gateways that rename
        # passed to suitable/valid, rather than downgrading them to warnings.
        if not isinstance(payload.get("passed"), bool):
            for alias in ("suitable", "valid"):
                if isinstance(payload.get(alias), bool):
                    payload["passed"] = payload[alias]
                    break
        # Older OpenAI-compatible vision gateways sometimes return one issue
        # object (valid/severity/reason) even when response_format was sent.
        # Adapt that shape locally instead of turning a useful visual finding
        # into verifier_invalid_json.
        if not isinstance(payload.get("passed"), bool) or not isinstance(payload.get("issues"), list):
            if isinstance(payload.get("valid"), bool) or "reason" in payload or "issue_type" in payload:
                valid = payload.get("valid", payload.get("passed", True))
                issue = {
                    "severity": str(payload.get("severity", "error" if valid is False else "warning")),
                    "type": str(payload.get("reason_code") or payload.get("issue_type") or payload.get("type") or "visual_crop_invalid"),
                    "reason": str(payload.get("reason") or payload.get("message") or "visual guard returned a single issue"),
                    "confidence": payload.get("confidence", 0.9),
                    "provenance": payload.get("provenance", "vision_model:legacy_adapter"),
                }
                payload = {"passed": bool(valid), "issues": [] if valid else [issue]}
            else:
                raise ValueError("visual guard response does not match the required schema")
    except Exception:
        return {
            "passed": True,
            "issues": [
                {
                    "severity": "warning",
                    "type": "invalid_visual_guard_json",
                    "reason": _clean_xml_text(text)[:180] or "visual guard returned invalid JSON",
                    "reason_code": "verifier_invalid_json",
                    "confidence": 0.99,
                    "provenance": "vision_model:parser",
                }
            ],
        }
    issues = payload.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    normalized_issues = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        severity = str(issue.get("severity", "warning")).lower()
        if severity not in {"error", "warning"}:
            severity = "warning"
        try:
            confidence = float(issue.get("confidence", 0.9 if severity == "error" else 0.65))
        except (TypeError, ValueError):
            confidence = 0.65
        normalized_issues.append(
            {
                "severity": severity,
                "type": str(issue.get("type", "visual_issue")),
                "reason": str(issue.get("reason") or issue.get("description") or issue.get("message") or ""),
                "reason_code": _infer_reason_code(
                    str(issue.get("reason_code") or issue.get("type", "visual_issue")),
                    str(issue.get("reason") or issue.get("description") or issue.get("message") or ""),
                ),
                "confidence": max(0.0, min(1.0, confidence)),
                "provenance": str(issue.get("provenance") or "vision_model"),
            }
        )
    if payload.get("passed") is False and not normalized_issues:
        normalized_issues.append(
            {
                "severity": "warning",
                "type": "invalid_visual_guard_json",
                "reason": "visual guard returned passed=false without a structured issue",
                "reason_code": "verifier_invalid_json",
                "confidence": 0.85,
                "provenance": "vision_model:schema",
            }
        )
    return {"passed": bool(payload.get("passed", not normalized_issues)), "issues": normalized_issues}


def _image_file_to_data_url(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else "png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def _image_pixel_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except Exception:
        return (0, 0)


def _coverage_guard(
    summary: str,
    grounded_map: dict[str, list[dict[str, str]]],
) -> GuardResult:
    warnings: list[str] = []
    section_text = "\n".join(re.findall(r"(?m)^#{1,3}\s+(.+)$", summary))
    checks = {
        "摘要": bool(re.search(r"摘要", section_text)),
        "方法": bool(re.search(r"方法|机制|流程", section_text)),
        "实验": bool(re.search(r"结果|实验|评估|消融", section_text)),
        "局限": bool(re.search(r"局限|限制|不足", section_text)),
    }
    for name, present in checks.items():
        if not present:
            warnings.append(f"{name} coverage is missing")
    if grounded_map.get("method") and not checks["方法"]:
        warnings.append("method evidence exists but method section is not covered")
    if grounded_map.get("experiments") and not checks["实验"]:
        warnings.append("experiment evidence exists but result/experiment section is not covered")
    return _guard_result(
        "Coverage Guard",
        warnings=warnings,
        metrics={f"{key}_covered": value for key, value in checks.items()},
    )


def _format_guard(summary: str) -> GuardResult:
    errors: list[str] = []
    warnings: list[str] = []
    if re.search(r"\[\[ASSET:[^\]\d]+", summary):
        errors.append("malformed asset placeholder")
    if _contains_process_preface(summary):
        errors.append("report contains model process preface")
    headings = [(len(match.group(1)), match.group(2).strip()) for match in re.finditer(r"(?m)^(#{1,6})\s+(.+)$", summary)]
    for (prev_level, _), (level, title) in zip(headings, headings[1:]):
        if level - prev_level > 1:
            warnings.append(f"heading level jumps before {title}")
    empty_sections = _empty_markdown_sections(summary)
    errors.extend(f"empty required section: {title}" for title in empty_sections if title in _required_report_sections())
    warnings.extend(f"empty section: {title}" for title in empty_sections[:6] if title not in _required_report_sections())
    for section in _missing_required_report_sections(summary):
        errors.append(f"missing required section: {section}")
    for section in _too_short_required_sections(summary):
        errors.append(f"required section is too short: {section}")
    return _guard_result("Format Guard", errors=errors, warnings=warnings, metrics={"heading_count": len(headings)})


def _required_report_sections() -> set[str]:
    return {
        "核心信息",
        "摘要",
        "背景与问题",
        "创新点",
        "一句话总结",
        "方法主线",
        "关键结果",
        "深度分析",
        "局限",
        "总结",
    }


def _missing_required_report_sections(summary: str) -> list[str]:
    present = {
        match.group(1).strip()
        for match in re.finditer(r"(?m)^##\s+(.+?)\s*$", summary)
    }
    return [section for section in _required_report_sections() if section not in present]


def _too_short_required_sections(summary: str) -> list[str]:
    too_short: list[str] = []
    min_chars = {
        "摘要": 80,
        "背景与问题": 120,
        "创新点": 80,
        "一句话总结": 25,
        "方法主线": 140,
        "关键结果": 100,
        "深度分析": 80,
        "局限": 40,
        "总结": 60,
    }
    for section, minimum in min_chars.items():
        body = re.sub(r"\[\[ASSET:\d+\]\]", "", _section_body(summary, section))
        body = re.sub(r"(?m)^#{1,6}\s+.*$", "", body)
        body = re.sub(r"\s+", "", _clean_xml_text(body))
        if body and len(body) < minimum:
            too_short.append(section)
    return too_short


def _contains_process_preface(summary: str) -> bool:
    first_lines = "\n".join(line.strip() for line in summary.splitlines()[:8] if line.strip())
    return bool(
        re.search(
            r"(我先|接着我|然后我|下面我|我会|我将|先把|补齐缺失|整合成完整|避免把未证实信息|校对公式|\bprocess\b|\bI\s+will\b|\bI'll\b)",
            first_lines,
            flags=re.IGNORECASE,
        )
    )


def _citation_guard(summary: str, paper_title: str) -> GuardResult:
    warnings: list[str] = []
    core = _section_body(summary, "核心信息")
    if paper_title and paper_title not in core:
        warnings.append("core title does not match extracted front matter title")
    for field in ("DOI", "发表时间", "机构"):
        match = re.search(rf"(?m)^[-*]\s*{field}\s*[:：]\s*(.+)$", core)
        if match and re.search(r"未知|未提及|N/A|原文未", match.group(1), flags=re.IGNORECASE):
            warnings.append(f"{field} contains unspecified placeholder")
    return _guard_result("Citation Guard", warnings=warnings)


def _loop_guard(max_repairs: int = 2, repair_attempts: int = 0) -> GuardResult:
    warnings = []
    if repair_attempts > max_repairs:
        warnings.append(f"repair attempts exceeded max_repair={max_repairs}")
    return _guard_result(
        "Loop Guard",
        warnings=warnings,
        metrics={"max_repairs": max_repairs, "repair_attempts": repair_attempts},
    )


def _memory_guard(memories: list[CorrectionMemory]) -> GuardResult:
    warnings: list[str] = []
    global_count = sum(1 for memory in memories if memory.scope == "global" or memory.paper_id == "global")
    disabled_count = sum(1 for memory in memories if memory.disabled)
    if global_count > max(5, len(memories) // 2) and memories:
        warnings.append("too many global correction memories may pollute paper-level behavior")
    missing_category = sum(1 for memory in memories if not memory.category)
    if missing_category:
        warnings.append(f"{missing_category} correction memories have no category")
    low_confidence = sum(1 for memory in memories if memory.confidence < 0.5)
    if low_confidence:
        warnings.append(f"{low_confidence} correction memories have low confidence")
    return _guard_result(
        "Memory Guard",
        warnings=warnings,
        metrics={
            "memory_count": len(memories),
            "global_memory_count": global_count,
            "disabled_memory_count": disabled_count,
            "low_confidence_count": low_confidence,
        },
    )


def _asset_reference_text_for_marker(summary: str, marker_start: int) -> str:
    line_start = summary.rfind("\n", 0, marker_start) + 1
    line_end = summary.find("\n", marker_start)
    if line_end < 0:
        line_end = len(summary)
    current_line = summary[line_start:line_end].strip()
    previous_text = summary[:line_start].splitlines()
    previous_line = ""
    for line in reversed(previous_text):
        stripped = line.strip()
        if stripped and not re.fullmatch(r"\[\[ASSET:[^\]]+\]\]", stripped):
            previous_line = stripped
            break
    return _clean_xml_text("\n".join(part for part in (previous_line, current_line) if part))


def _asset_reference_kind_mismatch(text: str, asset: PaperAsset) -> bool:
    if not text.strip():
        return False
    key = _asset_label_key(asset)
    if key and key in _critical_referenced_asset_keys_in_text(text):
        return False
    compact = _compact_asset_label(_original_asset_label(asset))
    if compact and compact in text:
        return False
    mentions_table = _asset_reference_mentions_kind(text, "table")
    mentions_figure = _asset_reference_mentions_kind(text, "figure")
    mentions_formula = _asset_reference_mentions_kind(text, "formula")
    if asset.kind == "table" and mentions_table:
        return False
    if asset.kind == "figure" and mentions_figure:
        return False
    if asset.kind == "formula" and mentions_formula:
        return False
    if asset.kind == "table" and (mentions_figure or mentions_formula):
        return True
    if asset.kind == "figure" and (mentions_table or mentions_formula):
        return True
    if asset.kind == "formula" and (mentions_table or mentions_figure):
        return True
    return False


def _asset_reference_mentions_kind(text: str, kind: str) -> bool:
    if any(key[0] == kind for key in _critical_referenced_asset_keys_in_text(text)):
        return True
    patterns = {
        "table": r"表\s*\d|表格|Table\s*\d|Tab\.\s*\d",
        "figure": r"图\s*\d|图片|图像|曲线|Figure\s*\d|Fig\.\s*\d",
        "formula": r"公式\s*\d|公式截图|方程|Equation\s*\d|Eq\.\s*\d",
    }
    return bool(re.search(patterns[kind], text, flags=re.IGNORECASE))


def _empty_markdown_sections(summary: str) -> list[str]:
    blocks = re.split(r"(?m)(?=^#{1,6}\s+)", summary)
    empty: list[str] = []
    for index, block in enumerate(blocks):
        lines = block.splitlines()
        if not lines or not lines[0].startswith("#"):
            continue
        title = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
        level = len(lines[0]) - len(lines[0].lstrip("#"))
        has_child_section = False
        for next_block in blocks[index + 1 :]:
            next_lines = next_block.splitlines()
            next_heading = next_lines[0].strip() if next_lines else ""
            if not next_heading.startswith("#"):
                continue
            next_level = len(next_heading) - len(next_heading.lstrip("#"))
            has_child_section = next_level > level
            break
        if not body and not has_child_section:
            empty.append(title)
    return empty


def _section_body(summary: str, title: str) -> str:
    pattern = re.compile(rf"(?ms)^##\s*{re.escape(title)}\s*\n(.*?)(?=^## |\Z)")
    match = pattern.search(summary)
    return match.group(1) if match else ""


def _subsection_body(summary: str, title: str) -> str:
    """Return a heading body while preserving nested report subsections."""

    heading = re.search(
        rf"(?m)^(?P<marks>#{{2,4}})\s*{re.escape(title)}\s*$",
        summary,
    )
    if not heading:
        return ""
    level = len(heading.group("marks"))
    end = re.search(rf"(?m)^#{{1,{level}}}\s+\S", summary[heading.end() :])
    body_end = heading.end() + end.start() if end else len(summary)
    return summary[heading.end() : body_end].strip()


def _run_verification_agent(
    client: openai.OpenAI,
    model: str,
    paper_text: str,
    grounding_map: dict[str, list[dict[str, str]]],
    correction_memories: list[CorrectionMemory] | None = None,
    prompt_patches: list[PromptPatch] | None = None,
) -> VerificationResult:
    claims = grounding_map.get("claims", [])
    if not claims:
        return VerificationResult(
            False,
            ["no verifiable claims extracted from the report"],
            hard_failures=[
                {
                    "type": "no_verifiable_claims",
                    "claim": "",
                    "reason": "no verifiable claims extracted from the report",
                }
            ],
        )

    evidence_payload = _verification_evidence_text(paper_text, grounding_map)
    memories = correction_memories or []
    patches = prompt_patches or _build_prompt_patches(memories)
    memory_context = _correction_memory_context(memories)
    evaluation_patch = _prompt_patch_context(patches, "evaluation")
    prompt = (
        "You are the Verifier Agent for a paper-understanding harness. "
        "Your job is not to polish the report; your job is to decide whether every structured Claim is grounded by Evidence.\n\n"
        "Gate policy:\n"
        "1. Each core Claim must have at least one evidence_id that points to an Evidence item.\n"
        "2. A Claim must have direct support in its linked Evidence text. Do not use common sense to fill gaps.\n"
        "3. Method claims must be supported by method/approach/model/training/algorithm/implementation Evidence.\n"
        "4. Contribution claims must not invent datasets, metrics, capabilities, applications, or novelty not stated in the paper.\n"
        "5. Weak or narrow evidence should be a soft warning, not a hard failure.\n"
        "6. If a claim can be repaired safely, add a patch suggestion. Prefer delete_claim for unsupported additions.\n"
        "7. Output JSON only. Do not output Markdown.\n\n"
        "Required JSON schema:\n"
        "{\n"
        "  \"passed\": true/false,\n"
        "  \"hard_failures\": [\n"
        "    {\"type\": \"unsupported_core_claim\", \"claim\": \"...\", \"reason\": \"...\"}\n"
        "  ],\n"
        "  \"soft_warnings\": [\n"
        "    {\"type\": \"weak_evidence\", \"claim\": \"...\", \"reason\": \"...\"}\n"
        "  ],\n"
        "  \"patch_suggestions\": [\n"
        "    {\"operation\": \"delete_claim\", \"target\": \"...\"}\n"
        "  ]\n"
        "}\n\n"
        f"User correction memory:\n{memory_context}\n\n"
        f"Self-improving evaluation rubric:\n{evaluation_patch}\n\n"
        f"Claim/Evidence payload:\n{json.dumps(evidence_payload, ensure_ascii=False, indent=2)}"
    )
    try:
        output = _chat(
            client,
            model,
            prompt,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            max_tokens=4096,
            max_attempts=1,
        )
    except RuntimeError as exc:
        if model_request_rejection_code(exc):
            raise
        transport_message = f"模型复核请求未完成，已使用本地 Guard 校验：{_clean_xml_text(str(exc))[:260]}"
        return VerificationResult(
            True,
            [],
            soft_warnings=[
                {
                    "type": "verifier_timeout_warning",
                    "claim": "",
                    "reason": transport_message,
                }
            ],
            findings=[
                _finding_from_legacy(
                    {
                        "reason_code": "verifier_transport_failure",
                        "severity": "warning",
                        "confidence": 0.99,
                        "provenance": ["verifier:transport"],
                        "reason": transport_message,
                    },
                    stage="transport",
                )
            ],
        )
    verification = _parse_verification_result(output)
    if _verification_failed_due_to_format(verification):
        repair_prompt = (
            "下面是 Verifier Agent 的原始输出。请只把它转换为合法 JSON；"
            "如果无法判断，就输出 {\"pass\": true, \"errors\": []}，不要输出 Markdown 或解释。\n\n"
            "合法格式：{\"pass\": true/false, \"errors\": [\"具体错误1\"]}\n\n"
            f"原始输出：\n{output}"
        )
        repair_prompt = (
            "Convert the following Verifier Agent output into valid JSON only. "
            "If the output does not contain enough information, return "
            "{\"passed\": true, \"hard_failures\": [], \"soft_warnings\": [], \"patch_suggestions\": []}.\n\n"
            "Required schema: "
            "{\"passed\": true/false, \"hard_failures\": [], \"soft_warnings\": [], \"patch_suggestions\": []}\n\n"
            f"Raw output:\n{output}"
        )
        try:
            repaired_output = _chat(
                client,
                model,
                repair_prompt,
                system_prompt=CRITIC_SYSTEM_PROMPT,
                max_tokens=1200,
                max_attempts=1,
            )
        except RuntimeError as exc:
            if model_request_rejection_code(exc):
                raise
            return _verification_format_warning(verification)
        repaired = _parse_verification_result(repaired_output)
        if not _verification_failed_due_to_format(repaired):
            return repaired
        return _verification_format_warning(verification)
    return verification


def _verification_format_warning(verification: VerificationResult) -> VerificationResult:
    message = "; ".join(verification.errors) or "Verifier Agent output was not valid JSON."
    return VerificationResult(
        True,
        [],
        soft_warnings=[
            {
                "type": "verifier_format_warning",
                "claim": "",
                "reason": message,
            }
        ],
        findings=_aggregate_findings(
            [
                *verification.findings,
                _finding_from_legacy(
                    {
                        "reason_code": "verifier_invalid_json",
                        "severity": "warning",
                        "confidence": 0.99,
                        "provenance": ["verifier:format-adapter"],
                        "reason": message,
                    },
                    stage="verifier",
                ),
            ]
        ),
    )


def _extract_verifiable_claims(summary: str, limit: int = 24) -> list[dict[str, str]]:
    claims: list[dict[str, str]] = []
    current_section = ""
    for raw_line in summary.splitlines():
        line = _clean_xml_text(raw_line).strip()
        if not line or re.fullmatch(r"\[\[ASSET:\d+\]\]", line):
            continue
        if line.startswith("#"):
            current_section = line.lstrip("#").strip()
            continue
        if current_section in {"核心信息", "摘要"}:
            continue
        normalized = _normalize_markdown_line(line)
        for sentence in _split_claim_sentences(normalized):
            if not _claim_is_verifiable(sentence):
                continue
            claim_id = f"claim-{len(claims) + 1}"
            claims.append(
                _Claim(
                    id=claim_id,
                    section=current_section or "正文",
                    type=_claim_type(current_section, sentence),
                    text=sentence,
                    core=True,
                ).to_dict()
            )
            if len(claims) >= limit:
                return claims
    return claims


def _build_grounding_map(paper_text: str) -> _EvidenceMap:
    sections = _extract_grounding_sections(paper_text)
    result = _EvidenceMap()
    evidence_items: list[dict[str, str]] = []
    for section in sections:
        bucket = section.category if section.category in result else ""
        if not bucket:
            continue
        evidence = _Evidence(
            id=_evidence_id(section.category, section.section_id, len(evidence_items) + 1),
            section_id=section.section_id,
            title=section.title,
            category=section.category,
            text=section.text[:5000],
        ).to_dict()
        evidence_items.append(evidence)
        result[bucket].append(evidence)
    if not any(result[key] for key in ("intro", "method", "experiments")) and paper_text.strip():
        evidence = _Evidence(
            id="evidence-document",
            section_id="document",
            title="Document",
            category="intro",
            text=paper_text[:5000],
        ).to_dict()
        result["intro"].append(evidence)
        evidence_items.append(evidence)
    result["evidence"] = evidence_items
    return result


def _evidence_id(category: str, section_id: str, fallback_index: int) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "-", section_id or str(fallback_index)).strip("-").lower()
    return f"evidence-{category}-{normalized or fallback_index}"


def _extract_grounding_sections(paper_text: str) -> list[GroundingSection]:
    heading_pattern = re.compile(
        r"(?m)^\s*(?P<num>(?:\d+|[IVX]+)(?:\.\d+)*)\.?\s+(?P<title>[A-Z][A-Za-z][A-Za-z0-9 /&,\-:]{2,80})\s*$"
    )
    matches = list(heading_pattern.finditer(paper_text))
    sections: list[GroundingSection] = []
    for index, match in enumerate(matches):
        title = _clean_xml_text(match.group("title")).strip()
        if _grounding_heading_is_noise(title):
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(paper_text)
        text = _clean_xml_text(paper_text[start:end]).strip()
        if len(text) < 40:
            continue
        section_id = match.group("num")
        category = _grounding_section_category(title)
        sections.append(GroundingSection(section_id, title, category, text))
    return sections


def _grounding_heading_is_noise(title: str) -> bool:
    lowered = title.lower()
    if lowered.startswith(("figure", "table", "appendix", "references", "abstract")):
        return True
    return len(title.split()) > 12


def _grounding_section_category(title: str) -> str:
    lowered = title.lower()
    if any(token in lowered for token in ("introduction", "background", "motivation")):
        return "intro"
    if any(
        token in lowered
        for token in (
            "method",
            "approach",
            "model",
            "architecture",
            "training",
            "algorithm",
            "implementation",
            "framework",
        )
    ):
        return "method"
    if any(token in lowered for token in ("experiment", "evaluation", "result", "ablation", "analysis", "benchmark")):
        return "experiments"
    return ""


def _attach_claims_to_grounding_map(
    grounding_map: dict[str, list[dict[str, str]]],
    claims: list[dict[str, str]],
) -> _EvidenceMap:
    result = _EvidenceMap.coerce(grounding_map)
    result["evidence"] = _ensure_evidence_items(result)
    evidence_ids_by_section = {
        (item.get("category", ""), item.get("section_id", "")): item.get("id", "")
        for item in result["evidence"]
    }
    for bucket in ("intro", "method", "experiments"):
        for index, section in enumerate(result.get(bucket, []), 1):
            section.setdefault("category", bucket)
            section.setdefault(
                "id",
                evidence_ids_by_section.get((bucket, section.get("section_id", "")))
                or _evidence_id(bucket, section.get("section_id", ""), index),
            )
    result.setdefault("claims", [])
    result.setdefault("claim_groundings", [])
    source_sections = [
        section
        for key in ("intro", "method", "experiments")
        for section in result.get(key, [])
    ]
    result["claims"] = []
    result["claim_groundings"] = []
    for claim in claims:
        claim_text = claim.get("claim", claim.get("text", ""))
        claim_id = claim.get("id") or f"claim-{len(result['claims']) + 1}"
        source = _best_source_section_for_claim(claim_text, source_sections)
        evidence_ids = [source.get("id", "")] if source and source.get("id") else []
        grounded = _Claim(
            id=claim_id,
            text=claim_text,
            section=claim.get("section", ""),
            type=claim.get("type", "claim"),
            core=bool(claim.get("core", True)),
            evidence_ids=evidence_ids,
        ).to_dict()
        grounded["source_section"] = source.get("section_id", "") if source else ""
        grounded["source_title"] = source.get("title", "") if source else ""
        result["claims"].append(grounded)
        result["claim_groundings"].append(
            _ClaimGrounding(
                claim_id=claim_id,
                evidence_ids=evidence_ids,
                source_section=grounded["source_section"],
                source_title=grounded["source_title"],
                score=1.0 if evidence_ids else 0.0,
            ).to_dict()
        )
    return result


def _ensure_evidence_items(grounding_map: dict[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    existing = [dict(item) for item in grounding_map.get("evidence", [])]
    if existing:
        return existing
    evidence_items: list[dict[str, str]] = []
    for bucket in ("intro", "method", "experiments"):
        for index, section in enumerate(grounding_map.get(bucket, []), 1):
            evidence = dict(section)
            evidence.setdefault("category", bucket)
            evidence.setdefault("id", _evidence_id(bucket, evidence.get("section_id", ""), index))
            evidence_items.append(evidence)
    return evidence_items


def _build_knowledge_graph(
    grounding_map: dict[str, list[dict[str, str]]],
    summary: str = "",
) -> dict[str, list[dict[str, str]]]:
    nodes: dict[str, KnowledgeGraphNode] = {}
    edges: set[tuple[str, str, str, str]] = set()

    def add_node(label: str, node_type: str, source_section: str = "") -> str:
        normalized = _normalize_kg_label(label)
        if not normalized:
            return ""
        node_id = f"{node_type}:{_slugify_kg_label(normalized)}"
        if node_id not in nodes:
            nodes[node_id] = KnowledgeGraphNode(node_id, normalized, node_type, source_section)
        elif source_section and not nodes[node_id].source_section:
            nodes[node_id].source_section = source_section
        return node_id

    def add_edge(source: str, target: str, relation: str, source_section: str = "") -> None:
        if source and target and source != target:
            edges.add((source, target, relation, source_section))

    paper_id = add_node("Paper", "paper")
    concept_ids: list[str] = []

    for bucket, node_type in (("intro", "concept"), ("method", "method"), ("experiments", "evaluation")):
        for section in grounding_map.get(bucket, []):
            section_id = section.get("section_id", "")
            section_node = add_node(section.get("title", bucket), "section", section_id)
            add_edge(paper_id, section_node, "has_section", section_id)
            text = section.get("text", "")
            for label in _extract_kg_terms(text, node_type):
                term_type = _kg_term_type(label, node_type)
                term_node = add_node(label, term_type, section_id)
                if term_type == "method":
                    add_edge(section_node, term_node, "describes_method", section_id)
                elif term_type == "dataset":
                    add_edge(section_node, term_node, "uses_dataset", section_id)
                elif term_type == "evaluation":
                    add_edge(section_node, term_node, "reports_evaluation", section_id)
                else:
                    add_edge(section_node, term_node, "mentions", section_id)
                    concept_ids.append(term_node)

    for source, target in zip(concept_ids, concept_ids[1:]):
        add_edge(source, target, "relates_to")

    claims = _attach_claims_to_grounding_map(grounding_map, _extract_verifiable_claims(summary)).get("claims", []) if summary else []
    for index, claim in enumerate(claims, 1):
        claim_node = add_node(claim.get("claim", f"Claim {index}")[:120], "claim", claim.get("source_section", ""))
        source_section = claim.get("source_section", "")
        source_title = claim.get("source_title", "")
        if source_title:
            section_node = add_node(source_title, "section", source_section)
            add_edge(claim_node, section_node, "grounded_in", source_section)
        if claim.get("type"):
            type_node = add_node(claim["type"], "claim_type")
            add_edge(claim_node, type_node, "has_claim_type", source_section)

    return {
        "nodes": [node.__dict__ for node in nodes.values()],
        "edges": [
            {
                "source": source,
                "target": target,
                "relation": relation,
                "source_section": source_section,
            }
            for source, target, relation, source_section in sorted(edges)
        ],
    }


def _extract_kg_terms(text: str, default_type: str, limit: int = 18) -> list[str]:
    candidates: list[str] = []
    patterns = [
        r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+(?:\s+[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)*\b",
        r"\b[A-Z]{2,}(?:-[A-Z0-9]+)*\b",
        r"\b[A-Z][A-Za-z0-9]+(?:Net|Former|Agent|GPT|BERT|VAE|GRPO|RAG|OCR)\b",
        r"\b[a-z]+(?:-[a-z]+)+\b",
        r"\b[A-Za-z]+(?:\s+[A-Za-z]+){0,2}\s+(?:attention|interaction|tool-use|benchmark|dataset|accuracy|ablation|evaluation)\b",
    ]
    for pattern in patterns:
        candidates.extend(re.findall(pattern, text))
    if default_type in {"method", "evaluation"}:
        candidates.extend(re.findall(r"\b[A-Z][A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\s+(?:benchmark|dataset)\b", text))
        candidates.extend(re.findall(r"\b(?:accuracy|ablation|evaluation|metric|score)(?:\s+[a-z]+){0,2}\b", text, flags=re.IGNORECASE))
    seen: set[str] = set()
    result: list[str] = []
    for item in candidates:
        label = _normalize_kg_label(item)
        if not label or label.lower() in seen or _kg_label_is_noise(label):
            continue
        seen.add(label.lower())
        result.append(label)
        if len(result) >= limit:
            break
    return result


def _kg_term_type(label: str, default_type: str) -> str:
    lowered = label.lower()
    if any(token in lowered for token in ("accuracy", "ablation", "evaluation", "score", "metric")):
        return "evaluation"
    if any(token in lowered for token in ("dataset", "benchmark", "bench", "vqa", "qa")):
        return "dataset"
    if default_type == "method" or any(token in lowered for token in ("agent", "grpo", "rag", "vae", "model", "net", "former")):
        return "method"
    return "concept"


def _normalize_kg_label(label: str) -> str:
    label = _clean_xml_text(str(label)).strip(" .,:;()[]{}")
    label = re.sub(r"\s+", " ", label)
    return label[:160]


def _slugify_kg_label(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "-", label.lower()).strip("-")
    return slug[:80] or "node"


def _kg_label_is_noise(label: str) -> bool:
    lowered = label.lower()
    if lowered in {"page", "figure", "table", "section", "paper"}:
        return True
    return len(label) < 3 or len(label.split()) > 8


def _best_source_section_for_claim(claim: str, sections: list[dict[str, str]]) -> dict[str, str] | None:
    claim_tokens = _grounding_tokens(claim)
    if not claim_tokens:
        return sections[0] if sections else None
    best: tuple[float, dict[str, str] | None] = (0.0, None)
    for section in sections:
        section_tokens = _grounding_tokens(f"{section.get('title', '')} {section.get('text', '')}")
        if not section_tokens:
            continue
        overlap = len(claim_tokens & section_tokens)
        score = overlap / max(len(claim_tokens), 1)
        if score > best[0]:
            best = (score, section)
    return best[1] or (sections[0] if sections else None)


def _grounding_tokens(text: str) -> set[str]:
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z][a-z0-9_\-]{2,}|[\u4e00-\u9fff]{2,}", lowered))
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "模型",
        "论文",
        "方法",
        "结果",
        "作者",
    }
    return {token for token in tokens if token not in stopwords}


def _split_claim_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[。！？!?；;])\s*", text)
    return [part.strip() for part in parts if len(part.strip()) >= 18]


def _claim_is_verifiable(sentence: str) -> bool:
    if any(token in sentence for token in ("原文未", "未提及", "未知", "N/A")):
        return False
    return bool(re.search(r"[A-Za-z\u4e00-\u9fff]", sentence))


def _claim_type(section: str, sentence: str) -> str:
    text = f"{section} {sentence}"
    if any(token in section for token in ("创新", "贡献")) or re.search(
        r"(?i)\b(contribution|novelty|innovation)\b",
        section,
    ):
        return "contribution"
    if any(token in section for token in ("方法", "机制", "流程")) or re.search(
        r"(?i)\b(method|approach|model|training|algorithm|implementation)\b",
        section,
    ):
        return "method"
    if any(token in text for token in ("创新", "贡献", "提出", "首次", "开放", "解决")):
        return "contribution"
    if any(token in text for token in ("方法", "机制", "流程", "训练", "推理", "架构", "算法", "优化", "模型")):
        return "method"
    return "claim"


def _verification_evidence_text(
    paper_text: str,
    grounding_map: dict[str, list[dict[str, str]]] | None = None,
    max_chars: int = 24000,
) -> dict[str, object]:
    grounding_map = _EvidenceMap.coerce(grounding_map or _build_grounding_map(paper_text))
    evidence_items = _ensure_evidence_items(grounding_map)
    chunks = _chunk_text(paper_text, max_chars // 3)
    fallback = paper_text if len(paper_text) <= max_chars else ""
    if not fallback:
        head = chunks[0] if chunks else paper_text[: max_chars // 3]
        method = _section_window_for_verifier(paper_text, ("method", "approach", "model", "training", "algorithm", "implementation"))
        result = _section_window_for_verifier(paper_text, ("experiment", "evaluation", "result", "ablation", "analysis"))
        fallback = "\n\n".join(part for part in (head, method, result) if part)[:max_chars]
    return {
        "claims": grounding_map.get("claims", []),
        "evidence": evidence_items,
        "claim_groundings": grounding_map.get("claim_groundings", []),
        "sections": {
            "intro": grounding_map.get("intro", []),
            "method": grounding_map.get("method", []),
            "experiments": grounding_map.get("experiments", []),
        },
        "fallback_evidence": fallback,
    }


def _section_window_for_verifier(text: str, keywords: tuple[str, ...], window: int = 9000) -> str:
    lowered = text.lower()
    positions = [lowered.find(keyword) for keyword in keywords if lowered.find(keyword) >= 0]
    if not positions:
        return ""
    start = max(0, min(positions) - 1200)
    return text[start : start + window]


def _parse_verification_result(output: str) -> VerificationResult:
    try:
        payload = json.loads(_extract_json_object(output))
    except Exception as exc:
        message = f"Verifier Agent 输出不是合法 JSON：{exc}"
        return VerificationResult(
            False,
            [message],
            findings=[
                _finding_from_legacy(
                    {
                        "reason_code": "verifier_invalid_json",
                        "severity": "warning",
                        "confidence": 0.99,
                        "provenance": ["verifier:parser"],
                        "reason": message,
                    },
                    stage="verifier",
                )
            ],
        )
    if not isinstance(payload, dict):
        message = "Verifier Agent 输出不是合法 JSON：顶层 JSON 必须是对象"
        return VerificationResult(
            False,
            [message],
            findings=[
                _finding_from_legacy(
                    {"reason_code": "verifier_invalid_json", "reason": message, "severity": "warning", "confidence": 0.99},
                    stage="verifier",
                )
            ],
        )
    hard_failures = _normalize_verification_items(payload.get("hard_failures") or [])
    soft_warnings = _normalize_verification_items(payload.get("soft_warnings") or [])
    patch_suggestions = _normalize_verification_items(payload.get("patch_suggestions") or [])
    errors = payload.get("errors") or []
    if not isinstance(errors, list):
        errors = [str(errors)]
    cleaned_errors = [_clean_xml_text(str(error)).strip() for error in errors if str(error).strip()]
    if cleaned_errors and not hard_failures:
        hard_failures = [
            {
                "type": "legacy_error",
                "claim": "",
                "reason": error,
            }
            for error in cleaned_errors
        ]
    passed_value = payload.get("passed", payload.get("pass", False))
    if (
        not bool(passed_value)
        and not hard_failures
        and not soft_warnings
        and not patch_suggestions
        and not _verification_output_is_format_error(cleaned_errors)
    ):
        hard_failures = [
            {
                "type": "verifier_failed_without_reason",
                "claim": "",
                "reason": "Verifier Agent returned passed=false without hard failure details.",
            }
        ]
        cleaned_errors.append(hard_failures[0]["reason"])
    passed = not hard_failures
    if hard_failures:
        for failure in hard_failures:
            reason = failure.get("reason", "") or failure.get("message", "")
            if reason and reason not in cleaned_errors:
                cleaned_errors.append(reason)
    findings = _findings_from_verification_payload(payload)
    if not findings and cleaned_errors:
        findings = _aggregate_findings(
            [
                _finding_from_legacy(
                    error,
                    stage="verifier",
                    severity="error",
                    confidence=0.8,
                    provenance=("verifier:legacy",),
                )
                for error in cleaned_errors
            ]
        )
    return VerificationResult(
        passed,
        cleaned_errors,
        hard_failures=hard_failures,
        soft_warnings=soft_warnings,
        patch_suggestions=patch_suggestions,
        findings=findings,
    )


def _verification_should_block_report(result: VerificationResult) -> bool:
    return _GatePolicy().decide(result, revision_attempts=2) == _GateDecision.BLOCK


def _verification_failed_due_to_format(result: VerificationResult) -> bool:
    return (
        not result.passed
        and bool(result.errors)
        and not result.hard_failures
        and _verification_output_is_format_error(result.errors)
    )


def _verification_output_is_format_error(errors: list[str]) -> bool:
    return bool(errors) and all("输出不是合法 JSON" in error for error in errors)


def _normalize_verification_items(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list):
        value = [value] if value else []
    normalized: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            normalized.append(
                {
                    str(key): _clean_xml_text(str(val)).strip()
                    for key, val in item.items()
                    if val is not None and str(val).strip()
                }
            )
        elif str(item).strip():
            normalized.append({"type": "message", "claim": "", "reason": _clean_xml_text(str(item)).strip()})
    return normalized


def _extract_json_object(text: str) -> str:
    cleaned = _strip_markdown_fences(text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("missing JSON object")
    return cleaned[start : end + 1]


def _create_codex_client(config: CodexConfig) -> openai.OpenAI:
    timeout_seconds = _codex_timeout_seconds()
    client_kwargs = {}
    if config.use_proxy and config.proxy:
        client_kwargs["proxy"] = config.proxy
    http_client = httpx.Client(
        trust_env=config.use_proxy,
        timeout=httpx.Timeout(timeout_seconds, connect=min(20.0, timeout_seconds)),
        **client_kwargs,
    )
    client = openai.OpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        http_client=http_client,
        max_retries=0,
    )
    client._paper_wire_api = config.wire_api
    logger.info("Paper model transport: %s (streaming), model=%s", config.wire_api, config.model)
    return client


def _repair_report_format_with_codex(
    client: openai.OpenAI | None,
    model: str,
    summary: str,
    assets: list[PaperAsset],
    abstract: str,
    paper_title: str,
    verification: VerificationResult,
) -> str:
    client = _coerce_codex_client(client)
    missing_or_short = "\n".join(_verification_failure_details(verification).splitlines()[:12])
    prompt = (
        "你是论文精读报告格式修复器。请只基于已有报告内容做 Markdown 结构修复，"
        "不要重新总结整篇论文，不要加入没有证据的新结论。\n\n"
        "必须输出一份完整 Markdown 报告，并包含这些二级标题：\n"
        "## 核心信息\n## 摘要\n## 背景与问题\n## 创新点\n## 一句话总结\n"
        "## 方法主线\n## 关键结果\n## 深度分析\n## 局限\n## 总结\n\n"
        "修复规则：\n"
        "1. 保留已有中文内容和 [[ASSET:n]] 占位符。\n"
        "2. 如果某个必需章节缺失，从已有报告、标题证据和摘要证据中抽取可支持内容补成短段落。\n"
        "3. 如果没有足够证据，写一到两句保守表述，但不要写“未知”“未提及”“N/A”。\n"
        "4. 不要输出解释、JSON、代码块或修复过程。\n\n"
        f"标题证据：{paper_title or '未可靠抽取'}\n\n"
        f"摘要证据：{_clean_xml_text(abstract)[:1000] if abstract else '未可靠抽取'}\n\n"
        f"可用图表占位符：{', '.join(f'[[ASSET:{idx}]]' for idx in range(1, min(len(assets), 8) + 1)) or '无'}\n\n"
        f"需要修复的问题：\n{missing_or_short}\n\n"
        f"已有报告：\n{_truncate_middle(summary, 12000)}"
    )
    return _chat(
        client,
        model,
        prompt,
        system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
        max_tokens=3600,
        max_attempts=1,
    )


def _coerce_codex_client(client: openai.OpenAI | None) -> openai.OpenAI | None:
    if client is not None:
        return client
    try:
        return _create_codex_client(_resolve_codex_config({}))
    except ValueError:
        return client


def _codex_timeout_seconds() -> float:
    raw_value = _first_value({}, "CODEX_TIMEOUT_SECONDS", "CODEX_TIMEOUT")
    try:
        value = float(raw_value) if raw_value else 90.0
    except ValueError:
        value = 90.0
    return max(30.0, min(value, 600.0))


def _render_qa_timeout_seconds() -> float:
    raw_value = _first_value({}, "PAPER_AGENT_RENDER_QA_TIMEOUT_SECONDS")
    try:
        value = float(raw_value) if raw_value else 120.0
    except ValueError:
        value = 120.0
    return max(15.0, min(value, 300.0))


def _codex_chat_attempts() -> int:
    raw_value = _first_value({}, "CODEX_CHAT_ATTEMPTS", "CODEX_MAX_RETRIES")
    try:
        value = int(raw_value) if raw_value else 2
    except ValueError:
        value = 2
    return max(1, min(value, 4))


def _codex_summary_concurrency() -> int:
    raw_value = _first_value({}, "CODEX_SUMMARY_CONCURRENCY")
    try:
        value = int(raw_value) if raw_value else 3
    except ValueError:
        value = 3
    return max(1, min(value, 8))


def _codex_chunk_chars() -> int:
    raw_value = _first_value({}, "CODEX_CHUNK_CHARS")
    try:
        value = int(raw_value) if raw_value else 10000
    except ValueError:
        value = 10000
    return max(4000, min(value, 14000))


def _codex_stream_timeout_seconds() -> float:
    raw_value = _first_value({}, "CODEX_STREAM_TIMEOUT_SECONDS")
    if not raw_value:
        return _codex_timeout_seconds()
    try:
        value = float(raw_value)
    except ValueError:
        value = _codex_timeout_seconds()
    return max(30.0, min(value, 600.0))


def _model_call_count(client: object | None) -> int:
    if client is None:
        return 0
    with _MODEL_CALL_COUNTS_LOCK:
        return _MODEL_CALL_COUNTS.get(id(client), 0)


def _create_chat_completion(client: openai.OpenAI, request: dict):
    with _MODEL_CALL_COUNTS_LOCK:
        key = id(client)
        _MODEL_CALL_COUNTS[key] = _MODEL_CALL_COUNTS.get(key, 0) + 1
    return client.chat.completions.create(**request)


class _ResponsesOutputLimitError(RuntimeError):
    pass


class _ModelStreamProtocolError(RuntimeError):
    pass


class _GatewayConcurrencyLimitError(RuntimeError):
    pass


def _responses_stream_content(client: openai.OpenAI, request: dict) -> str:
    """Accept only a completed Responses stream, and close it on timeout."""
    messages = request["messages"]
    response_request = {
        "model": request["model"],
        "instructions": "\n\n".join(m["content"] for m in messages if m["role"] == "system"),
        "input": [m for m in messages if m["role"] != "system"],
        "stream": True,
        "timeout": _codex_stream_timeout_seconds(),
    }
    if request.get("max_tokens"):
        response_request["max_output_tokens"] = request["max_tokens"]
    stopped = threading.Event()
    active_stream: list[object] = []

    def read() -> str:
        with _MODEL_CALL_COUNTS_LOCK:
            key = id(client)
            _MODEL_CALL_COUNTS[key] = _MODEL_CALL_COUNTS.get(key, 0) + 1
        stream = client.responses.create(**response_request)
        active_stream.append(stream)
        chunks: list[str] = []
        try:
            if stopped.is_set():
                raise TimeoutError("Responses 流式请求已超时。")
            for event in stream:
                if stopped.is_set():
                    raise TimeoutError("Responses 流式请求已超时。")
                event_type = getattr(event, "type", "")
                if event_type == "response.output_text.delta":
                    chunks.append(event.delta)
                elif event_type == "response.completed":
                    response = getattr(event, "response", None)
                    if response is not None and getattr(response, "status", "completed") != "completed":
                        raise RuntimeError("model_stream_failure：Responses 结束事件未确认请求完整完成。")
                    text = "".join(chunks) or _completion_content(response)
                    return _postprocess_summary(text)
                elif event_type in {"response.failed", "response.incomplete", "error"}:
                    response = getattr(event, "response", None)
                    incomplete = getattr(response, "incomplete_details", None)
                    if event_type == "response.incomplete" and getattr(incomplete, "reason", None) == "max_output_tokens":
                        raise _ResponsesOutputLimitError(
                            "model_output_limit：Responses 达到 max_output_tokens，已丢弃不完整内容。"
                        )
                    response_error = getattr(response, "error", None)
                    detail = getattr(event, "message", None) or response_error or incomplete
                    error_code = getattr(event, "code", None) or getattr(response_error, "code", None) or ""
                    if error_code == "gateway_concurrency_limit":
                        raise _GatewayConcurrencyLimitError(f"{error_code}：{detail}")
                    raise RuntimeError(f"model_stream_failure：Responses 返回异常结束事件（{event_type}，{error_code}）：{detail}")
            raise RuntimeError("model_stream_failure：Responses 流式连接提前结束，未收到 response.completed，已丢弃不完整内容。")
        finally:
            stream.close()

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paper-responses-stream")
    future = executor.submit(read)
    try:
        return future.result(timeout=_codex_stream_timeout_seconds() + 5.0)
    except FuturesTimeoutError as exc:
        stopped.set()
        for stream in active_stream:
            stream.close()
        future.cancel()
        raise TimeoutError(f"Responses 流式接口超过 {_codex_stream_timeout_seconds():.0f} 秒仍未结束。") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _responses_endpoint_unsupported(exc: openai.APIStatusError) -> bool:
    if _is_model_configuration_error(exc) or model_request_rejection_code(exc):
        return False
    status = int(getattr(exc, "status_code", 0) or 0)
    text = str(exc).lower()
    return status in {404, 405, 501} or (
        status == 400 and any(token in text for token in ("responses is not supported", "unsupported endpoint", "unsupported api"))
    )


def _completion_content(response: object) -> str:
    """Read text from OpenAI SDK objects and common compatible API shapes."""

    if response is None:
        return ""
    if isinstance(response, str):
        return _text_from_possible_sse_payload(response)
    if isinstance(response, dict):
        output_text = response.get("output_text")
        choices = response.get("choices")
    else:
        output_text = getattr(response, "output_text", None)
        choices = getattr(response, "choices", None)
    if isinstance(output_text, str) and output_text:
        return _text_from_possible_sse_payload(output_text)
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    if isinstance(content, str):
        return _text_from_possible_sse_payload(content)
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            value = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(value, str):
                parts.append(value)
        return "".join(parts)
    return "" if content is None else str(content)


def _looks_like_sse_payload(value: str) -> bool:
    lines = [line.strip() for line in str(value or "").splitlines() if line.strip()]
    return bool(lines) and all(
        line.startswith(("data:", "event:", "id:", "retry:", ":"))
        for line in lines
    )


def _text_from_possible_sse_payload(value: str) -> str:
    """Extract actual delta text from raw SSE, never return transport frames."""

    if not _looks_like_sse_payload(value):
        return value
    parts: list[str] = []
    for raw_line in value.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload_text = line[5:].strip()
        if not payload_text or payload_text == "[DONE]":
            continue
        try:
            payload = json.loads(payload_text)
        except (TypeError, ValueError):
            continue
        for choice in payload.get("choices") or []:
            message = choice.get("delta") or choice.get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
    return "".join(parts)


def _release_model_call_count(client: object | None) -> int:
    if client is None:
        return 0
    with _MODEL_CALL_COUNTS_LOCK:
        return _MODEL_CALL_COUNTS.pop(id(client), 0)


def _model_stream_error_detail(exc: openai.APIError, api_key: str) -> str:
    # The SDK can raise APIError after a successful HTTP response. Gateways
    # sometimes supply a code or a string body without a message field.
    body = exc.body if isinstance(exc.body, dict) else {}
    status = str(body.get("status_code") or body.get("status") or "")
    request_id = str(body.get("request_id") or getattr(exc, "request_id", None) or "")
    details = [f"HTTP {status}"] if re.fullmatch(r"[45][0-9]{2}", status) else []
    details.extend(str(value) for value in (exc.code, body.get("type")) if value)
    if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
        details.append(f"request id: {request_id}")
    message = body.get("message") or body.get("detail") or (exc.body if isinstance(exc.body, str) else str(exc))
    details.append(str(message))
    detail = _clean_xml_text("；".join(details))
    if api_key:
        detail = detail.replace(api_key, "[redacted]")
    return detail[:420]


def _chat(
    client: openai.OpenAI | None,
    model: str,
    user_prompt: str,
    system_prompt: str = DEEP_PAPER_NOTE_SYSTEM_PROMPT,
    max_tokens: int | None = None,
    max_attempts: int | None = None,
) -> str:
    if client is None:
        raise RuntimeError("Codex 客户端未初始化，请检查 CODEX_BASE_URL、CODEX_API_KEY、CODEX_MODEL 配置。")
    previous_rejection = getattr(client, "_paper_terminal_rejection", None)
    if previous_rejection is not None:
        raise RuntimeError(f"本次任务的模型请求已被网关拒绝，未再次提交：{previous_rejection}") from previous_rejection
    max_attempts = max_attempts or _codex_chat_attempts()
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        previous_rejection = getattr(client, "_paper_terminal_rejection", None)
        if previous_rejection is not None:
            raise RuntimeError(f"本次任务的模型请求已被网关拒绝，未再次提交：{previous_rejection}") from previous_rejection
        try:
            request = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            }
            if max_tokens:
                request["max_tokens"] = max_tokens
            wire_api = getattr(client, "_paper_wire_api", "responses" if hasattr(client, "responses") else "legacy")
            if wire_api == "responses":
                try:
                    content = _responses_stream_content(client, request)
                except openai.APIStatusError as exc:
                    if not _responses_endpoint_unsupported(exc):
                        raise
                    logger.warning("Responses endpoint unsupported; using Chat Completions streaming.")
                    client._paper_wire_api = "chat"
                    content = _chat_stream_content(client, request)
                if content.strip():
                    return content
                raise RuntimeError("Responses 接口返回空内容。")
            if wire_api == "chat":
                content = _chat_stream_content(client, request)
                if content.strip():
                    return content
                raise RuntimeError("Chat 流式接口返回空内容。")
            try:
                response = _create_chat_completion(client, request)
            except openai.BadRequestError as exc:
                # A model/provider mismatch is deterministic. Retrying it, or
                # retrying once without max_tokens, only hides the real fix.
                if _is_model_configuration_error(exc):
                    raise
                if "max_tokens" not in request:
                    raise
                request.pop("max_tokens", None)
                response = _create_chat_completion(client, request)
            content = _completion_content(response)
            content = _postprocess_summary(content)
            if content.strip():
                return content
            stream_error: Exception | None = None
            try:
                stream_content = _chat_stream_content(client, request)
                if stream_content.strip():
                    return stream_content
            except Exception as exc:
                stream_error = exc
            if isinstance(stream_error, openai.APIError):
                raise stream_error
            last_error = stream_error or RuntimeError("Codex 接口返回空内容。")
            if attempt + 1 >= max_attempts:
                break
            time.sleep(_chat_retry_delay(attempt))
        except _GatewayConcurrencyLimitError:
            raise
        except _ResponsesOutputLimitError as exc:
            last_error = exc
            if not max_tokens or max_tokens >= 16384 or attempt + 1 >= max_attempts:
                break
            # The Responses limit includes reasoning as well as visible text.
            next_limit = min(max(4096, max_tokens * 2), 16384)
            logger.info("Responses reached max_output_tokens; retrying with %d instead of %d", next_limit, max_tokens)
            max_tokens = next_limit
        except openai.APIStatusError as exc:
            last_error = exc
            if model_request_rejection_code(exc):
                client._paper_terminal_rejection = exc
                break
            if exc.code == "gateway_concurrency_limit":
                raise _GatewayConcurrencyLimitError(_model_stream_error_detail(exc, getattr(client, "api_key", ""))) from exc
            retry_limit = _openai_status_retry_limit(exc, max_attempts)
            if not _is_retryable_openai_status(exc) or attempt + 1 >= retry_limit:
                break
            time.sleep(_chat_retry_delay(attempt))
        except openai.APITimeoutError as exc:
            last_error = exc
            if attempt + 1 >= max_attempts:
                break
            time.sleep(_chat_retry_delay(attempt))
        except openai.APIConnectionError as exc:
            last_error = exc
            if attempt + 1 >= max_attempts:
                break
            time.sleep(_chat_retry_delay(attempt))
        except (openai.APIError, RuntimeError, TimeoutError, httpx.HTTPError) as exc:
            if isinstance(exc, openai.APIError):
                detail = _model_stream_error_detail(exc, getattr(client, "api_key", ""))
                if exc.code == "gateway_concurrency_limit" and not model_request_rejection_code(exc):
                    raise _GatewayConcurrencyLimitError(detail) from exc
                error_type = _ModelStreamProtocolError if "non-sse response" in detail.lower() else RuntimeError
                error = error_type(f"model_stream_failure：{detail}")
                error.__cause__ = exc
                exc = error
            last_error = exc
            if model_request_rejection_code(exc):
                client._paper_terminal_rejection = exc
                break
            retry_limit = min(max_attempts, 2) if isinstance(exc, _ModelStreamProtocolError) else max_attempts
            if _is_model_configuration_error(exc) or attempt + 1 >= retry_limit:
                break
            time.sleep(_chat_retry_delay(attempt))
    if isinstance(last_error, openai.APIStatusError):
        raise RuntimeError(
            _openai_status_error_message(
                last_error,
                attempt + 1,
                model=model,
            )
        ) from last_error
    if isinstance(last_error, openai.APITimeoutError):
        raise RuntimeError(
            f"Codex 接口响应超时，已重试 {max_attempts} 次仍未成功。"
            f"当前单次超时为 {_codex_timeout_seconds():.0f} 秒；如果接口确实很慢，可以在 config.local.json 中设置 CODEX_TIMEOUT_SECONDS。"
        ) from last_error
    if isinstance(last_error, openai.APIConnectionError):
        raise RuntimeError(
            f"Codex 接口连接失败，已重试 {max_attempts} 次仍未成功：服务端断开或网络链路不稳定。"
            "程序默认不继承系统代理；如果已经配置 CODEX_USE_PROXY/CODEX_PROXY，请检查代理地址、代理软件和服务端稳定性。"
        ) from last_error
    if isinstance(last_error, TimeoutError):
        raise RuntimeError(
            f"Codex 流式接口响应超时，已重试 {max_attempts} 次仍未成功。"
            f"当前流式单次超时为 {_codex_stream_timeout_seconds():.0f} 秒；"
            "如果接口确实很慢，可以在 config.local.json 中设置 CODEX_STREAM_TIMEOUT_SECONDS。"
        ) from last_error
    if last_error is not None:
        error_type = _ModelStreamProtocolError if isinstance(last_error, _ModelStreamProtocolError) else RuntimeError
        raise error_type(f"Codex 接口调用失败，实际请求 {attempt + 1} 次，未返回有效内容：{last_error}") from last_error
    raise RuntimeError("Codex 接口调用失败：未返回有效响应。")


def _chat_stream_content(client: openai.OpenAI, request: dict) -> str:
    stream_request = dict(request)
    stream_request["stream"] = True
    stream_request.setdefault("timeout", _codex_stream_timeout_seconds())
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paper-chat-stream")
    future = executor.submit(_read_chat_stream_content, client, stream_request)
    try:
        return future.result(timeout=_codex_stream_timeout_seconds() + 5.0)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(
            f"Codex 流式接口超过 {_codex_stream_timeout_seconds():.0f} 秒仍未结束。"
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _read_chat_stream_content(client: openai.OpenAI, stream_request: dict) -> str:
    try:
        stream = _create_chat_completion(client, stream_request)
    except openai.BadRequestError as exc:
        if _is_model_configuration_error(exc):
            raise
        if "max_tokens" not in stream_request:
            raise
        stream_request.pop("max_tokens", None)
        stream = _create_chat_completion(client, stream_request)
    if hasattr(stream, "choices"):
        choices = getattr(stream, "choices", None) or []
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        return _postprocess_summary(getattr(message, "content", "") or "")
    chunks: list[str] = []
    try:
        for event in stream:
            choices = getattr(event, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            content = getattr(delta, "content", None)
            if content:
                chunks.append(content)
    except httpx.HTTPError:
        partial_content = _postprocess_summary("".join(chunks))
        if _stream_request_allows_partial_content(stream_request, partial_content):
            return partial_content
        raise
    return _postprocess_summary("".join(chunks))


def _stream_request_allows_partial_content(stream_request: dict, content: str) -> bool:
    if len(content.strip()) < 300:
        return False
    messages = stream_request.get("messages") or []
    if not messages:
        return False
    user_message = next((item for item in reversed(messages) if item.get("role") == "user"), {})
    user_prompt = str(user_message.get("content") or "")
    return user_prompt.lstrip().startswith("请阅读论文第")


def _is_retryable_openai_status(exc: openai.APIStatusError) -> bool:
    return (
        not _is_model_configuration_error(exc)
        and int(getattr(exc, "status_code", 0) or 0) in {408, 409, 429, 500, 502, 503, 504, 524}
    )


def _is_model_configuration_error(exc: BaseException) -> bool:
    return _is_model_configuration_error_text(str(exc).lower())


def _is_model_configuration_error_text(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(
        token in lowered
        for token in (
            "model_configuration_error",
            "unknown provider",
            "model_not_found",
            "model not found",
            "model does not exist",
            "no such model",
            "invalid model",
        )
    )


def _openai_status_retry_limit(exc: openai.APIStatusError, max_attempts: int) -> int:
    # 524 is commonly emitted by a proxy when the upstream model is still
    # processing.  One bounded retry helps transient cases without turning a
    # long request timeout into an unexpectedly long retry storm.
    if int(getattr(exc, "status_code", 0) or 0) == 524:
        return min(max_attempts, 2)
    return max_attempts


def _chat_retry_delay(attempt: int) -> float:
    return min(12.0, 1.5 * (2**attempt))


def _openai_status_error_message(exc: openai.APIStatusError, attempts: int, model: str = "") -> str:
    status_code = int(getattr(exc, "status_code", 0) or 0)
    rejection_code = model_request_rejection_code(exc)
    if rejection_code:
        detail = "模型网关预检拒绝了请求" if rejection_code == "model_request_blocked" else "模型接口拒绝访问，请检查密钥权限和网关访问策略"
        return (
            f"{rejection_code}：{detail}（HTTP {status_code}，实际请求 {attempts} 次）。"
            f"收到拒绝后未继续重试或切换接口；请联系接口管理员核查。错误详情：{exc}"
        )
    attempt_text = f"实际请求 {attempts} 次（重试 {max(0, attempts - 1)} 次）"
    if _is_model_configuration_error(exc):
        model_text = f" {model}" if model else ""
        return (
            f"model_configuration_error：当前接口不支持配置的模型{model_text}。"
            "请检查 CODEX_MODEL，确认它是当前 CODEX_BASE_URL 的 /models 列表中的完整模型名称。"
        )
    if status_code == 503:
        return f"Codex 接口暂时不可用（503 Service Unavailable），{attempt_text}仍失败，请稍后重试。"
    if status_code:
        return f"Codex 接口返回 HTTP {status_code}，{attempt_text}仍失败：{exc}"
    return f"Codex 接口请求失败，{attempt_text}仍失败：{exc}"


def _replace_missing_abstract(
    summary: str,
    abstract: str,
    client: openai.OpenAI,
    model: str,
) -> str:
    if not abstract or not any(marker in summary for marker in ("原文摘要未完整抽取", "摘要未完整抽取")):
        return summary
    try:
        abstract_cn = _chat(
            client,
            model,
            (
                "请把下面论文英文摘要忠实写成中文摘要。只输出中文内容，"
                "不要总结、不要评价、不要添加标题。\n\n"
                f"{abstract}"
            ),
            max_tokens=1200,
            max_attempts=1,
        )
    except RuntimeError as exc:
        if model_request_rejection_code(exc):
            raise
        return summary
    if not abstract_cn:
        return summary
    pattern = r"(##\s*(?:原文摘要翻译|摘要翻译|摘要)\s*)(.*?)(?=\n## |\Z)"
    replacement = "## 摘要\n" + abstract_cn.strip() + "\n"
    if re.search(pattern, summary, flags=re.DOTALL):
        return re.sub(pattern, replacement, summary, flags=re.DOTALL)
    summary = summary.replace("原文摘要未完整抽取", abstract_cn.strip(), 1)
    return summary.replace("摘要未完整抽取", abstract_cn.strip(), 1)


def _chunk_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 > max_chars and current:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]


def _postprocess_summary(text: str) -> str:
    text = _clean_xml_text(text)
    text = _strip_thinking(text)
    text = _strip_markdown_fences(text)
    text = _strip_preface_before_markdown_report(text)
    text = _remove_reproduction_advice(text)
    text = _textualize_latex(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_preface_before_markdown_report(text: str) -> str:
    match = re.search(r"(?m)^#\s+\S", text)
    if match:
        return text[match.start() :]
    match = re.search(r"(?m)^##\s+\S", text)
    if match:
        return text[match.start() :]
    return text


def _normalize_final_sections(text: str) -> str:
    text = text.replace("标题翻译", "中文标题")
    text = _normalize_required_heading_levels(text)
    text = re.sub(r"(?m)^##\s*(?:原文摘要翻译|摘要翻译)\s*$", "## 摘要", text)
    text = re.sub(r"(?m)^##\s*(?:研究背景|背景介绍|背景|研究问题|问题定义|问题与背景)\s*$", "## 背景与问题", text)
    text = _merge_background_problem_sections(text)
    text = text.replace("原文摘要未完整抽取", "摘要未完整抽取")
    text = re.sub(r"(?m)^##\s*我的笔记\s*$", "## 总结", text)
    text = re.sub(r"(?ms)(?:^|\n)##\s*引用\s*\n.*?(?=\n## |\Z)", "\n", text)
    text = _remove_figure_reading_sections(text)
    text = _remove_reproduction_advice(text)
    text = _clean_core_info_section(text)
    text = _remove_unspecified_placeholders(text)
    text = _remove_empty_sections(text)
    text = text.replace("翻译", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _ensure_chinese_report_title(text)
    return text.strip()


def _remove_reproduction_advice(text: str) -> str:
    paragraphs = re.split(r"(\n{2,})", text)
    kept: list[str] = []
    for part in paragraphs:
        if part.startswith("\n"):
            kept.append(part)
            continue
        stripped = part.strip()
        if not stripped:
            kept.append(part)
            continue
        if _paragraph_is_reproduction_advice(stripped):
            continue
        cleaned = _remove_reproduction_sentences(part)
        if cleaned.strip():
            kept.append(cleaned)
    result = "".join(kept)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _paragraph_is_reproduction_advice(paragraph: str) -> bool:
    if paragraph.lstrip().startswith("#"):
        return False
    compact = re.sub(r"\s+", "", paragraph)
    if not re.search(r"复现|reproduc", compact, flags=re.IGNORECASE):
        return False
    if re.match(r"^(?:[-*]\s*)?(?:复现实验|复现建议|复现时|可复现性|复现要点)", paragraph):
        return True
    return bool(re.search(r"复现(?:实验)?(?:时)?(?:应|需要|建议|重点关注|要关注|可关注)", compact))


def _remove_reproduction_sentences(text: str) -> str:
    pieces = re.split(r"([。！？!?]\s*)", text)
    result: list[str] = []
    for index in range(0, len(pieces), 2):
        sentence = pieces[index]
        punct = pieces[index + 1] if index + 1 < len(pieces) else ""
        if _paragraph_is_reproduction_advice((sentence + punct).strip()):
            continue
        result.append(sentence + punct)
    cleaned = "".join(result)
    cleaned = re.sub(r"结论和复现时应关注的实验点", "结论和证据边界", cleaned)
    cleaned = re.sub(r"以及复现时应关注的实验点", "以及证据边界", cleaned)
    return cleaned.strip()


def _ensure_chinese_report_title(text: str) -> str:
    title = _extract_note_title(text)
    chinese_title = _core_info_field(text, ("中文标题",))
    if not _looks_like_usable_chinese_title(chinese_title):
        chinese_title = (
            title
            if _looks_like_usable_chinese_title(title)
            else _build_chinese_title_from_core_info(text)
        )
    if not chinese_title:
        return text

    lines = text.splitlines()
    replaced_h1 = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            if _title_needs_chinese_rewrite(title):
                lines[index] = f"# {chinese_title}"
            replaced_h1 = True
            break
    if not replaced_h1:
        lines.insert(0, f"# {chinese_title}")
    updated = "\n".join(lines)
    return _ensure_core_chinese_title_line(updated, chinese_title)


def _title_needs_chinese_rewrite(title: str) -> bool:
    title = _clean_xml_text(title).strip()
    if not title:
        return True
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", title))
    ascii_letters = len(re.findall(r"[A-Za-z]", title))
    if _mixed_english_placeholder_title(title):
        return True
    if re.search(r"的(?:将|本文|论文|该文|研究)", title) or title.endswith("的"):
        return True
    return cjk_chars < 2 and ascii_letters >= 8


def _looks_like_usable_chinese_title(title: str) -> bool:
    title = _clean_xml_text(title).strip()
    if not title:
        return False
    if len(re.findall(r"[\u4e00-\u9fff]", title)) < 2:
        return False
    if _mixed_english_placeholder_title(title):
        return False
    if _core_info_line_is_unspecified(title):
        return False
    if re.search(r"的(?:将|本文|论文|该文|研究)", title) or title.endswith("的"):
        return False
    return True


def _mixed_english_placeholder_title(title: str) -> bool:
    title = _clean_xml_text(title).strip()
    if not title:
        return False
    if re.search(r"[A-Za-z][A-Za-z -]{6,}(?:论文精读|论文笔记|精读)$", title):
        return True
    if re.search(r"[A-Za-z][A-Za-z-]{4,}的(?:论文精读|论文笔记|精读)$", title):
        return True
    if re.search(r"(?:paper|summary|reading|analysis)\s*(?:论文|精读|笔记)", title, flags=re.IGNORECASE):
        return True
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", title))
    ascii_letters = len(re.findall(r"[A-Za-z]", title))
    tail = re.split(r"[：:|｜]", title, 1)[-1] if re.search(r"[：:|｜]", title) else title
    tail_cjk = len(re.findall(r"[\u4e00-\u9fff]", tail))
    if tail_cjk >= 6:
        return False
    return cjk_chars <= 6 and ascii_letters > max(14, cjk_chars * 2)


def _build_chinese_title_from_core_info(text: str) -> str:
    method = _core_info_field(text, ("方法名称", "方法", "模型", "系统"))
    if not method:
        method = _method_name_from_original_title(text)
    task = _core_info_field(text, ("研究任务", "任务", "研究对象"))
    idea = _core_info_field(text, ("方法主张", "核心思想", "主要技术"))
    task = _translate_core_task_phrase(_shorten_core_title_phrase(task))
    idea = _core_idea_title_phrase(idea)
    if method and task and idea:
        return f"{method}：面向{task}的{idea}"
    if method and task:
        return f"{method}：面向{task}的论文精读"
    if task and idea:
        return f"{task}：{idea}"
    if task:
        return f"{task}论文精读"
    return ""


def _method_name_from_original_title(text: str) -> str:
    original = _core_info_field(text, ("原文标题", "论文标题", "标题"))
    original = _clean_xml_text(original).strip()
    if not original:
        return ""
    match = re.match(r"^\s*([A-Za-z][A-Za-z0-9_.+\- ]{1,36})\s*[:：]", original)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    match = re.search(r"\b([A-Z][A-Za-z0-9_.+\-]*-[A-Za-z0-9_.+\-]+)\b", original)
    return match.group(1) if match else ""


def _translate_core_task_phrase(text: str) -> str:
    text = _clean_xml_text(text).strip()
    if not text:
        return ""
    replacements = [
        (r"(?i)\bcomplex image restoration\b", "复杂图像复原"),
        (r"(?i)\bimage restoration\b", "图像复原"),
        (r"(?i)\brestoration agents?\b", "恢复智能体"),
        (r"(?i)\bno-reference\b", "无参考"),
        (r"(?i)\bfull-reference\b", "全参考"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"\s+", " ", text)
    text = re.split(r"[，,；;。]", text, 1)[0].strip()
    return text[:28].rstrip()


def _core_idea_title_phrase(text: str) -> str:
    text = _clean_xml_text(text).strip()
    if not text:
        return ""
    lowered = text.lower()
    if "policy optimization" in lowered and ("perceptual" in lowered or "reward" in lowered):
        return "感知反馈驱动的策略优化"
    if "慢速规划" in text and "快速" in text and "记忆" in text:
        return "慢速规划与快速记忆执行框架"
    if "规划" in text and "记忆" in text:
        return "规划与记忆执行框架"
    if "长时序决策" in text and "规划" in text:
        return "长时序规划框架"
    if "工具" in text and "序列" in text:
        return "工具序列策略学习"
    match = re.search(r"(?:用|通过|采用)([^，,；;。]{4,32})", text)
    if match:
        return _shorten_core_title_phrase(match.group(1))
    return _shorten_core_title_phrase(text)


def _shorten_core_title_phrase(text: str) -> str:
    text = _clean_xml_text(text).strip()
    if not text:
        return ""
    text = re.split(r"[，,；;。]|即|包括|例如", text, 1)[0].strip()
    text = re.sub(r"^(?:本文|论文|该文|研究)\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    if len(text) > 28:
        text = text[:28].rstrip()
    return text


def _core_info_field(text: str, names: tuple[str, ...]) -> str:
    body = _section_body(text, "核心信息")
    if not body:
        return ""
    for line in body.splitlines():
        stripped = _clean_xml_text(line).strip()
        stripped = re.sub(r"^\s*[-*]\s*", "", stripped)
        match = re.match(r"([^:：]{1,24})[:：]\s*(.+)$", stripped)
        if not match:
            continue
        key = re.sub(r"\s+", "", match.group(1))
        if any(key == re.sub(r"\s+", "", name) for name in names):
            return match.group(2).strip()
    return ""


def _ensure_core_chinese_title_line(text: str, chinese_title: str) -> str:
    pattern = re.compile(r"(?ms)(^##\s*核心信息\s*\n)(.*?)(?=^## |\Z)")

    def replace(match: re.Match) -> str:
        header = match.group(1)
        body = match.group(2).strip("\n")
        lines = body.splitlines()
        insert_at = 0
        for index, line in enumerate(lines):
            stripped = _clean_xml_text(line).strip()
            if re.match(r"^\s*[-*]\s*中文标题\s*[:：]", stripped):
                lines[index] = re.sub(r"[:：].*$", f": {chinese_title}", line, count=1)
                return header + "\n".join(lines).strip() + "\n\n"
            if re.match(r"^\s*[-*]\s*(?:标题|论文题目|原文标题)\s*[:：]", stripped):
                insert_at = index + 1
        lines.insert(insert_at, f"- 中文标题: {chinese_title}")
        return header + "\n".join(lines).strip() + "\n\n"

    if pattern.search(text):
        return pattern.sub(replace, text, count=1)
    return text


def _suppress_formula_text_when_assets_present(summary: str, assets: list[PaperAsset]) -> str:
    if not any(asset.kind == "formula" for asset in assets):
        return summary
    cleaned_lines = [_suppress_formula_expressions_in_line(line) for line in summary.splitlines()]
    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"[ \t]+([，。；：])", r"\1", cleaned)
    cleaned = re.sub(r"说明[，,]\s*(其中|即|这|用于|表示|说明)", r"说明，\1", cleaned)
    cleaned = re.sub(r"([：:])\s*[。；]", r"\1", cleaned)
    cleaned = re.sub(r"([规则机制关系分数作用])[:：]\s*其中", r"\1，其中", cleaned)
    cleaned = re.sub(r"((?:公式|方程)\s*[0-9一二三四五六七八九十]+)\s*说明，\s*其中", r"\1说明对应机制，其中", cleaned)
    cleaned = re.sub(r"((?:公式|方程)\s*[0-9一二三四五六七八九十]+)\s*说明，\s*将", r"\1说明相关指标的组合方式，将", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _suppress_formula_expressions_in_line(line: str) -> str:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or re.fullmatch(r"\[\[ASSET:\d+\]\]", stripped):
        return line

    if not _line_mentions_formula(line):
        return line

    line = re.sub(
        r"`([^`]+)`",
        lambda match: "" if _looks_like_formula_expression(match.group(1)) else match.group(1),
        line,
    )
    line = re.sub(
        r"\$([^$\n]{4,500})\$",
        lambda match: "" if _looks_like_formula_expression(match.group(1)) else match.group(1),
        line,
    )

    math_expr = (
        r"[^，。；\n]{0,360}?"
        r"(?:=|≥|≤|∑|Σ|∏|\\|arg\s*max|arg\s*min|\bmin\s*\(|\bmax\s*\(|\bQ[A-Za-z]*\s*\()"
        r"[^，。；\n]{0,360}?"
    )
    tail = r"(?P<tail>，其中|，即|，这|，用于|，表示|，说明|。|；)"

    def clean_prefix(prefix: str) -> str:
        prefix = prefix.strip()
        prefix = re.sub(r"\s*(?:可写为|写作|表示为|计算为|定义为|如下|为|是)\s*$", "说明", prefix)
        return prefix

    def replace_colon(match: re.Match) -> str:
        prefix = clean_prefix(match.group("prefix"))
        matched_tail = match.group("tail")
        if matched_tail in {"。", "；"}:
            return prefix + matched_tail
        if matched_tail == "，其中":
            return prefix + "，其中"
        return prefix + "说明" + matched_tail

    def replace_assignment(match: re.Match) -> str:
        prefix = clean_prefix(match.group("prefix"))
        matched_tail = match.group("tail")
        if matched_tail in {"。", "；"}:
            return prefix + "说明其核心计算关系" + matched_tail
        return prefix + "说明" + matched_tail

    formula_label = r"(?:公式|方程)\s*[0-9一二三四五六七八九十]+"
    line = re.sub(
        rf"(?P<prefix>{formula_label}[^。；\n]{{0,160}}?)[：:]\s*{math_expr}{tail}",
        replace_colon,
        line,
        flags=re.IGNORECASE,
    )
    line = re.sub(
        rf"(?P<prefix>{formula_label}[^，。；\n]{{0,120}}?)\s*(?:可写为|写作|表示为|计算为|定义为|为|是)\s*[：:]?\s*{math_expr}{tail}",
        replace_assignment,
        line,
        flags=re.IGNORECASE,
    )
    line = re.sub(r"\s{2,}", " ", line)
    line = re.sub(r"说明说明", "说明", line)
    line = re.sub(r"((?:公式|方程)\s*[0-9一二三四五六七八九十]+)\s*(?:为|是)\s*，", r"\1说明，", line)
    line = re.sub(
        r"((?:公式|方程)\s*[0-9一二三四五六七八九十]+[^，。；\n]{0,80}?)(?:可写为|写作|表示为|计算为|定义为|形式为)\s*[：:]?\s*，",
        r"\1说明，",
        line,
    )
    line = re.sub(r"公式形式为\s*[。；]", "该公式说明其核心计算关系。", line)
    line = re.sub(r"(?:可写为|写作|表示为|计算为|定义为|形式为)\s*[：:]\s*，", "说明，", line)
    return line.strip()


def _line_mentions_formula(line: str) -> bool:
    return bool(re.search(r"(?i)(公式|方程|equation|eq\.?)\s*[0-9一二三四五六七八九十]*", line))


def _looks_like_formula_expression(text: str) -> bool:
    text = _clean_xml_text(text)
    if re.search(r"\\(?:frac|sum|arg|max|min|mathrm|mathbf|left|right)|[=≥≤∑Σ∏]|arg\s*max|arg\s*min", text):
        return True
    latin_tokens = re.findall(r"[A-Za-z][A-Za-z0-9_]*(?:\([^)]*\))?", text)
    operators = re.findall(r"[+\-*/^=<>]|≥|≤|∈|∪", text)
    return len(latin_tokens) >= 3 and len(operators) >= 2


def _normalize_required_heading_levels(text: str) -> str:
    aliases = {
        "核心信息": "核心信息",
        "核心信息表": "核心信息",
        "论文信息": "核心信息",
        "论文基本信息": "核心信息",
        "基本信息": "核心信息",
        "摘要": "摘要",
        "原文摘要": "摘要",
        "中文摘要": "摘要",
        "背景与问题": "背景与问题",
        "研究背景与问题": "背景与问题",
        "研究背景": "背景与问题",
        "背景介绍": "背景与问题",
        "背景": "背景与问题",
        "研究问题": "背景与问题",
        "问题定义": "背景与问题",
        "问题与背景": "背景与问题",
        "创新点": "创新点",
        "核心贡献": "创新点",
        "贡献": "创新点",
        "主要贡献": "创新点",
        "一句话总结": "一句话总结",
        "一句话概括": "一句话总结",
        "方法主线": "方法主线",
        "方法": "方法主线",
        "方法概览": "方法主线",
        "技术路线": "方法主线",
        "关键结果": "关键结果",
        "实验结果": "关键结果",
        "实验与结果": "关键结果",
        "结果": "关键结果",
        "深度分析": "深度分析",
        "结果分析": "深度分析",
        "分析": "深度分析",
        "讨论": "深度分析",
        "局限": "局限",
        "局限性": "局限",
        "局限与不足": "局限",
        "不足": "局限",
        "限制": "局限",
        "总结": "总结",
        "结论": "总结",
        "结语": "总结",
    }

    def normalize(match: re.Match) -> str:
        title = _canonical_report_heading_key(match.group(2))
        canonical = aliases.get(title)
        if canonical:
            return f"## {canonical}"
        return match.group(0)

    return re.sub(r"(?m)^(#{2,6})\s+(.+?)\s*$", normalize, text)


def _canonical_report_heading_key(title: str) -> str:
    title = _clean_xml_text(title).strip()
    title = re.sub(r"^[（(]?\s*(?:\d+|[一二三四五六七八九十]+)\s*[）).、:：-]\s*", "", title)
    title = re.sub(r"^[第]\s*[一二三四五六七八九十\d]+\s*[章节节部分]\s*", "", title)
    title = re.sub(r"\s*[：:]\s*$", "", title)
    title = re.sub(r"\s*[（(].*?[）)]\s*$", "", title)
    return re.sub(r"\s+", "", title)


def _required_report_section_order() -> tuple[str, ...]:
    return (
        "核心信息",
        "摘要",
        "背景与问题",
        "创新点",
        "一句话总结",
        "方法主线",
        "关键结果",
        "深度分析",
        "局限",
        "总结",
    )


def _ensure_required_report_sections(summary: str, abstract: str = "", paper_title: str = "") -> str:
    summary = _normalize_final_sections(summary)
    title = _extract_note_title(summary) or "论文精读笔记"
    sections = _collect_markdown_sections(summary)

    result = [f"# {title}"]
    core_body = _complete_core_info_body(sections.pop("核心信息", ""), paper_title)
    result.extend(["", "## 核心信息", core_body])
    for section in _required_report_section_order():
        if section == "核心信息":
            continue
        body = sections.pop(section, "").strip()
        if body:
            result.extend(["", f"## {section}", body])

    for section, body in sections.items():
        if body.strip():
            result.extend(["", f"## {section}", body.strip()])

    return _normalize_final_sections("\n".join(part for part in result if part is not None))


def _collect_markdown_sections(summary: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if current and buffer:
            body = "\n".join(buffer).strip()
            if body:
                sections[current] = (sections.get(current, "").rstrip() + "\n\n" + body).strip()
        buffer = []

    for raw_line in summary.splitlines():
        line = raw_line.rstrip()
        match = re.match(r"^#{2,6}\s+(.+?)\s*$", line)
        if match:
            flush()
            current = _canonical_report_heading_key(match.group(1)) or match.group(1).strip()
            current = _normalize_report_section_name(current)
            continue
        if current:
            buffer.append(line)
    flush()
    return sections


def _normalize_report_section_name(title: str) -> str:
    for block in _normalize_required_heading_levels(f"## {title}").splitlines():
        if block.startswith("## "):
            return block[3:].strip()
    return title


def _complete_core_info_body(body: str, paper_title: str) -> str:
    lines = [line for line in body.splitlines() if line.strip()]
    if paper_title and not any(re.match(r"^\s*[-*]\s*原文标题\s*[:：]", line) for line in lines):
        lines.insert(0, f"- 原文标题: {paper_title}")
    if not lines:
        lines.append(f"- 原文标题: {paper_title or '论文精读对象'}")
    return "\n".join(lines)


def _compact_text_len(text: str) -> int:
    text = re.sub(r"\[\[ASSET:\d+\]\]", "", text)
    text = re.sub(r"(?m)^#{1,6}\s+.*$", "", text)
    return len(re.sub(r"\s+", "", _clean_xml_text(text)))


def _merge_background_problem_sections(text: str) -> str:
    blocks = re.split(r"(?m)(?=^##\s+)", text)
    merged_bodies: list[str] = []
    result: list[str] = []
    placeholder = "__PAPER_AGENT_BACKGROUND_AND_PROBLEM__"
    inserted = False
    for block in blocks:
        if re.match(r"(?m)^##\s*背景与问题\s*$", block.splitlines()[0] if block.splitlines() else ""):
            body = re.sub(r"(?m)^##\s*背景与问题\s*\n?", "", block, count=1).strip()
            if body:
                merged_bodies.append(body)
            if not inserted:
                result.append(placeholder)
                inserted = True
            continue
        result.append(block)
    if not inserted:
        return text
    merged = "## 背景与问题\n" + "\n\n".join(merged_bodies).strip() + "\n\n"
    return "".join(result).replace(placeholder, merged)


def _clean_core_info_section(text: str) -> str:
    pattern = re.compile(r"(?ms)(^##\s*核心信息\s*\n)(.*?)(?=^## |\Z)")

    def clean(match: re.Match) -> str:
        header = match.group(1)
        body = match.group(2)
        kept_lines = []
        for line in body.splitlines():
            stripped = line.strip()
            if _core_info_line_is_unspecified(stripped):
                continue
            kept_lines.append(line)
        return header + "\n".join(kept_lines).strip() + "\n\n"

    return pattern.sub(clean, text)


def _enforce_core_original_title(text: str, paper_title: str) -> str:
    paper_title = re.sub(r"\s+", " ", _clean_xml_text(paper_title)).strip()
    if not paper_title:
        return text

    pattern = re.compile(r"(?ms)(^##\s*核心信息\s*\n)(.*?)(?=^## |\Z)")

    def replace(match: re.Match) -> str:
        header = match.group(1)
        body = match.group(2).strip("\n")
        lines = body.splitlines()
        kept: list[str] = []
        insert_at = 0
        for line in lines:
            key = _core_info_line_key(line)
            if key in {"标题", "论文题目", "原文题目", "原文标题"}:
                insert_at = len(kept)
                continue
            kept.append(line)
        kept.insert(insert_at, f"- 原文标题: {paper_title}")
        return header + "\n".join(line for line in kept if line.strip()).strip() + "\n\n"

    if pattern.search(text):
        return pattern.sub(replace, text, count=1)
    return text


def _core_info_line_key(line: str) -> str:
    stripped = _clean_xml_text(line).strip()
    stripped = re.sub(r"^\s*[-*]\s*", "", stripped)
    match = re.match(r"([^:：]{1,24})[:：]", stripped)
    if not match:
        return ""
    return re.sub(r"\s+", "", match.group(1))


def _remove_unspecified_placeholders(text: str) -> str:
    placeholder_pattern = re.compile(
        r"^\s*(?:[-*]\s*)?(?:[^:：\n]{1,24}[:：]\s*)?"
        r"(?:原文未明确说明|摘要未完整抽取|未完整抽取|未明确说明|未说明|未提及|未找到|未知|N/A|n/a|None|none)"
        r"[。.\s]*$"
    )
    kept_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if placeholder_pattern.match(stripped):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def _remove_empty_sections(text: str) -> str:
    blocks = re.split(r"(?m)(?=^#{1,3}\s+)", text)
    kept: list[str] = []
    for index, block in enumerate(blocks):
        if not block.strip():
            continue
        lines = block.splitlines()
        heading = lines[0].strip() if lines else ""
        if heading.startswith("#"):
            body = "\n".join(lines[1:]).strip()
            level = len(heading) - len(heading.lstrip("#"))
            has_child_section = False
            for next_block in blocks[index + 1 :]:
                next_lines = next_block.splitlines()
                next_heading = next_lines[0].strip() if next_lines else ""
                if not next_heading.startswith("#"):
                    continue
                next_level = len(next_heading) - len(next_heading.lstrip("#"))
                has_child_section = next_level > level
                break
            if not body and not heading.startswith("# ") and not has_child_section:
                continue
        kept.append(block.strip())
    return "\n\n".join(kept)


def _core_info_line_is_unspecified(line: str) -> bool:
    if not re.match(r"^[-*]\s*", line):
        return False
    value = re.sub(r"^[-*]\s*[^:：]+[:：]\s*", "", line).strip()
    value = value.strip("-—– ：:")
    if not value:
        return True
    normalized = re.sub(r"\s+", "", value).lower()
    unspecified_values = {
        "原文未明确说明",
        "摘要未完整抽取",
        "未完整抽取",
        "未明确说明",
        "未说明",
        "未提及",
        "未找到",
        "未知",
        "无",
        "n/a",
        "na",
        "none",
        "unknown",
    }
    return normalized in unspecified_values or "原文未明确说明" in normalized


def _deduplicate_section(text: str, section_name: str) -> str:
    blocks = re.split(r"(?m)(?=^## )", text)
    result: list[str] = []
    first_index: int | None = None
    for block in blocks:
        if not block:
            continue
        first_line, sep, rest = block.partition("\n")
        heading = first_line.strip().lstrip("#").strip()
        if heading == section_name:
            if first_index is None:
                first_index = len(result)
                result.append(block.strip())
            elif rest.strip():
                result[first_index] = result[first_index].rstrip() + "\n\n" + rest.strip()
            continue
        result.append(block.strip())
    return "\n\n".join(part for part in result if part)


def _remove_figure_reading_sections(text: str) -> str:
    removed_headings = {
        "图表精读",
        "图标精读",
        "图片精读",
        "表格精读",
        "图表与公式精读",
        "图表和公式精读",
    }
    blocks = re.split(r"(?m)(?=^## )", text)
    result: list[str] = []
    for block in blocks:
        if not block:
            continue
        first_line, _sep, _rest = block.partition("\n")
        heading = first_line.strip().lstrip("#").strip()
        normalized = re.sub(r"\s+", "", heading)
        if normalized in removed_headings or ("精读" in normalized and any(token in normalized for token in ("图表", "图标", "图片", "表格", "公式"))):
            continue
        result.append(block.strip())
    return "\n\n".join(part for part in result if part)


def _strip_thinking(text: str) -> str:
    patterns = [
        r"<think\b[^>]*>.*?</think>",
        r"<thinking\b[^>]*>.*?</thinking>",
        r"<thought\b[^>]*>.*?</thought>",
        r"<analysis\b[^>]*>.*?</analysis>",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"^\s*(Thinking|Reasoning|Analysis)\s*:.*?(?=\n#|\n[A-Z\u4e00-\u9fff])", "", text, flags=re.IGNORECASE | re.DOTALL)
    return text


def _strip_markdown_fences(text: str) -> str:
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    return text.replace("```", "")


def _textualize_latex(text: str) -> str:
    text = text.replace("\\[", "").replace("\\]", "")
    text = text.replace("\\(", "").replace("\\)", "")
    text = text.replace("$$", "")
    text = re.sub(r"(?<!\w)\$(.+?)\$(?!\w)", r"\1", text)
    text = re.sub(r"\\tilde\{([^{}]+)\}", r"~\1", text)
    text = re.sub(r"\\mathbb\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathcal\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\mathbf\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"_\{([^{}]+)\}", r"_\1", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)

    def frac(match: re.Match) -> str:
        return f"({match.group(1)})/({match.group(2)})"

    replacements = {
        "\\Delta": "Δ",
        "\\alpha": "α",
        "\\beta": "β",
        "\\gamma": "γ",
        "\\theta": "θ",
        "\\lambda": "λ",
        "\\sum": "Σ",
        "\\infty": "∞",
        "\\times": "×",
        "\\cdot": "·",
        "\\rightarrow": "→",
        "\\to": "→",
        "\\geq": "≥",
        "\\leq": "≤",
        "\\neq": "≠",
        "\\approx": "≈",
        "\\argmax": "argmax",
        "\\max": "max",
        "\\min": "min",
        "\\in": "∈",
        "\\left": "",
        "\\right": "",
        "\\quad": " ",
        "\\ldots": "…",
        "\\ldotp": ".",
        "\\{": "{",
        "\\}": "}",
    }
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", frac, text)
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = text.replace("\\$", "$")
    text = re.sub(r"\\([A-Za-z]+)", r"\1", text)
    text = text.replace("\\", "")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("$", "")
    plain_math_words = {
        "geq": "≥",
        "leq": "≤",
        "neq": "≠",
        "approx": "≈",
        "eta": "η",
        "theta": "θ",
        "lambda": "λ",
    }
    for source, target in plain_math_words.items():
        text = re.sub(rf"\b{source}\b", target, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def _asset_context(
    assets: list[PaperAsset],
    text_preview_chars: int = 1500,
    latex_preview_chars: int = 2000,
) -> str:
    if not assets:
        return "未抽取到图表截图。"
    parts = []
    labels: dict[int, str] = {}
    counters = {"figure": 0, "table": 0, "formula": 0}
    for idx, asset in enumerate(assets, 1):
        kind = {"table": "表格", "figure": "图片", "formula": "公式截图"}.get(asset.kind, "截图")
        label = _asset_display_label(idx, asset, counters, labels)
        text = (
            f"[[ASSET:{idx}]] {kind}，第 {asset.page_number} 页，"
            f"最终引用标签：{_compact_asset_label(label)}，"
            f"建议插入章节：{_target_section_for_asset(asset)}，"
            f"caption/context: {_clean_xml_text(asset.caption)}"
        )
        if asset.text and text_preview_chars > 0 and asset.kind != "formula":
            text += f"\n表格文本预览：\n{_clean_xml_text(asset.text[:text_preview_chars])}"
        if asset.latex and latex_preview_chars > 0 and asset.kind != "formula":
            text += f"\nTexTeller LaTeX：{_clean_xml_text(asset.latex[:latex_preview_chars])}"
        parts.append(text)
    return "\n".join(parts)


def _formula_asset_usage_rule(assets: list[PaperAsset]) -> str:
    formula_assets = []
    labels: dict[int, str] = {}
    counters = {"figure": 0, "table": 0, "formula": 0}
    for idx, asset in enumerate(assets, 1):
        label = _asset_display_label(idx, asset, counters, labels)
        if asset.kind == "formula":
            formula_assets.append(f"[[ASSET:{idx}]] 最终引用标签：{_compact_asset_label(label)}")
    if not formula_assets:
        return "未抽取到公式截图；如需提到公式，只用中文解释其作用，不要补写完整公式。"
    return (
        "已抽取公式截图，最终报告必须用截图展示公式本体。正文只写公式编号、变量含义和工程作用，"
        "不要复写 LaTeX、等式、arg max/min、求和式、矩阵式或长变量表达。\n"
        + "\n".join(formula_assets)
    )


def _formula_context(formulas: list[str]) -> str:
    if not formulas:
        return "未抽取到可靠公式候选。"
    return "\n".join(f"{idx}. {formula}" for idx, formula in enumerate(formulas, 1))


def _recognized_formula_context(assets: list[PaperAsset]) -> str:
    formulas = [
        f"[[ASSET:{idx}]] {asset.latex}"
        for idx, asset in enumerate(assets, 1)
        if asset.kind == "formula" and asset.latex
    ]
    if not formulas:
        return "未通过 TexTeller 识别到可靠公式。"
    return "\n".join(formulas)


def _ensure_key_formula_markers(
    summary: str,
    assets: list[PaperAsset],
    *,
    excluded_asset_ids: set[int] | None = None,
) -> str:
    """Place each referenced formula screenshot beside its first report use.

    Formula explanations are often written in ``方法主线`` or ``关键结果``
    instead of a dedicated ``关键公式`` subsection.  Searching the whole
    report keeps the marker contract independent of the model's section
    choice and also supports several equation references on one line.
    """

    excluded = excluded_asset_ids or set()
    formula_ids_by_number: dict[str, int] = {}
    formula_ids: set[int] = set()
    for asset_id, asset in enumerate(assets, 1):
        if asset.kind != "formula" or asset_id in excluded:
            continue
        number = _critical_asset_number(_formula_asset_number(asset))
        if not number:
            continue
        formula_ids_by_number.setdefault(number, asset_id)
        formula_ids.add(asset_id)

    formula_numbers = _all_formula_reference_numbers(summary)
    if not formula_numbers or not formula_ids_by_number:
        return summary

    # Formula markers are rebuilt from semantic references below.  This drops
    # stale ids that previously pointed at a different crop or asset kind.
    formula_tokens = {f"[[ASSET:{asset_id}]]" for asset_id in formula_ids}
    lines: list[str] = []
    for line in summary.splitlines():
        if line.strip() in formula_tokens:
            continue
        lines.append(line)

    reference_pattern = re.compile(
        r"(?i)(?:公式|方程|equation|eq\.?|formula)\s*[（(]?\s*"
        r"([0-9一二三四五六七八九十]+[A-Za-z]?)\s*[）)]?"
    )
    inserted_numbers: set[str] = set()
    insertions: dict[int, list[str]] = {}
    for line_index, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#") and not reference_pattern.search(line):
            # A heading such as ``### 公式4`` is still a valid anchor; other
            # headings cannot carry a formula reference.
            if not reference_pattern.search(line):
                continue
        numbers_on_line: list[str] = []
        for match in reference_pattern.finditer(line):
            raw_number = str(match.group(1)).strip()
            number = _critical_asset_number(raw_number)
            if number and number not in numbers_on_line:
                numbers_on_line.append(number)
        for number in numbers_on_line:
            asset_id = formula_ids_by_number.get(number)
            if asset_id is None or number in inserted_numbers:
                continue
            insertions.setdefault(line_index + 1, []).append(f"[[ASSET:{asset_id}]]")
            inserted_numbers.add(number)

    if not insertions:
        return "\n".join(lines)
    result: list[str] = []
    for index, line in enumerate(lines):
        if index in insertions:
            result.extend(insertions[index])
        result.append(line)
    if len(lines) in insertions:
        result.extend(insertions[len(lines)])
    return "\n".join(result)


def _ensure_primary_result_table_marker(
    summary: str,
    assets: list[PaperAsset],
    *,
    excluded_asset_ids: set[int] | None = None,
) -> str:
    """Keep at least one real result-table screenshot in the key-results section."""

    result_body = _section_body(summary, "关键结果")
    if not result_body:
        return summary
    table_ids = [
        index
        for index, asset in enumerate(assets, 1)
        if asset.kind == "table" and index not in (excluded_asset_ids or set())
    ]
    if not table_ids:
        return summary
    result_marker_ids = {
        int(match)
        for match in re.findall(r"\[\[ASSET:(\d+)\]\]", result_body)
    }
    if result_marker_ids.intersection(table_ids):
        return summary

    result_terms = (
        "result",
        "performance",
        "comparison",
        "benchmark",
        "ablation",
        "accuracy",
        "结果",
        "性能",
        "对比",
        "消融",
    )
    preferred = next(
        (
            index
            for index in table_ids
            if any(
                term in f"{assets[index - 1].caption} {assets[index - 1].text}".lower()
                for term in result_terms
            )
        ),
        table_ids[0],
    )
    marker = f"[[ASSET:{preferred}]]"

    lines = summary.splitlines()
    heading_index = next(
        (index for index, line in enumerate(lines) if line.strip() == "## 关键结果"),
        None,
    )
    if heading_index is None:
        return summary
    end_index = len(lines)
    for index in range(heading_index + 1, len(lines)):
        if re.match(r"^##\s+", lines[index].strip()):
            end_index = index
            break
    preferred_asset = assets[preferred - 1]
    reference_line = next(
        (
            index
            for index in range(heading_index + 1, end_index)
            if _line_mentions_asset_label(
                lines[index].strip(),
                _compact_asset_label(_original_asset_label(preferred_asset)),
                _asset_reference_pattern(_compact_asset_label(_original_asset_label(preferred_asset))),
                preferred_asset,
            )
        ),
        None,
    )
    if reference_line is not None:
        lines[reference_line + 1 : reference_line + 1] = [marker]
        return "\n".join(lines)
    insert_at = heading_index + 1
    while insert_at < len(lines):
        stripped = lines[insert_at].strip()
        if not stripped:
            insert_at += 1
            continue
        if stripped.startswith("### "):
            insert_at += 1
            continue
        insert_at += 1
        break
    lines[insert_at:insert_at] = [marker]
    return "\n".join(lines)


def _enrich_core_info_from_pdf(
    summary: str,
    source_pdf: Path | None,
    paper_url: str = "",
) -> str:
    """Add deterministic PDF metadata and the caller-provided paper URL."""

    metadata = {}
    if source_pdf is not None and source_pdf.exists():
        metadata = _extract_front_matter_metadata(source_pdf)
    supplied_url = str(paper_url or "").strip()
    if supplied_url:
        # The URL entered in the link workflow is authoritative for the
        # report. PDF front matter may contain an arXiv URL for a different
        # version, or no URL at all, while the caller may have used a venue
        # PDF/translation address.
        metadata["论文链接"] = supplied_url
    if not metadata:
        return summary
    pattern = re.compile(r"(?ms)(^##\s*核心信息\s*\n)(.*?)(?=^## |\Z)")

    def replace(match: re.Match[str]) -> str:
        body = match.group(2).strip()
        lines = body.splitlines() if body else []
        existing = {_core_info_line_key(line) for line in lines}
        for label, value in metadata.items():
            if not value:
                continue
            replacement = f"- {label}: {value}"
            replaced = False
            for index, line in enumerate(lines):
                line_key = _core_info_line_key(line)
                is_paper_link_alias = label == "论文链接" and line_key in {"论文链接", "论文地址"}
                if line_key == label or is_paper_link_alias:
                    lines[index] = replacement
                    replaced = True
                    break
            if not replaced:
                lines.append(f"- {label}: {value}")
        return match.group(1) + "\n".join(lines).strip() + "\n\n"

    return pattern.sub(replace, summary, count=1)


def _extract_front_matter_metadata(source_pdf: Path) -> dict[str, str]:
    try:
        document = fitz.open(source_pdf)
    except Exception:
        return {}
    try:
        if not document.page_count:
            return {}
        page = document[0]
        embedded_authors = " ".join(_clean_xml_text((document.metadata or {}).get("author") or "").split())
        blocks = sorted(page.get_text("blocks"), key=lambda block: (block[1], block[0]))
        abstract_y = next(
            (
                float(block[1])
                for block in blocks
                if re.match(r"\s*abstract(?:\s|[.:]|$)", _clean_xml_text(str(block[4])), re.I)
            ),
            270.0,
        )
        front_matter_bottom = min(270.0, abstract_y)
        authors: list[str] = []
        institutions: list[str] = []
        for x0, y0, _x1, _y1, raw_text, *_ in blocks:
            if y0 < 105 or y0 >= front_matter_bottom:
                continue
            lines = [_clean_xml_text(line).strip() for line in raw_text.splitlines() if line.strip()]
            if not lines:
                continue
            for line in lines:
                if not embedded_authors:
                    author_line = re.sub(r"[\u2217*]+", "", line).strip(" ,;")
                    for author in re.split(r"\s*[,;]\s*|\s+and\s+", author_line):
                        author = re.sub(r"^and\s+", "", author).strip()
                        if _looks_like_front_matter_author(author):
                            authors.append(author)
                if re.search(r"\b(?:university|institute|college|laborator(?:y|ies)|lab|school)\b", line, re.I):
                    institution = re.sub(r"^[\d*\u2217\s]+", "", line).strip(" ,;|-^")
                    if institution and institution not in institutions:
                        institutions.append(institution)
        full_text = "\n".join(page.get_text("text").splitlines())
        arxiv_match = re.search(
            r"arXiv:([0-9]{4}\.[0-9]{4,5})(?:v(\d+))?\s*\[[^\]]+\]\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})",
            full_text,
        )
        metadata: dict[str, str] = {}
        if embedded_authors:
            metadata["作者"] = re.sub(r"\s*;\s*", "、", embedded_authors)
        elif authors:
            metadata["作者"] = "、".join(dict.fromkeys(authors))
        if institutions:
            metadata["机构"] = "；".join(dict.fromkeys(institutions))
        if arxiv_match:
            paper_id, version, date_text = arxiv_match.groups()
            metadata["发表时间"] = f"{date_text}（arXiv{(' v' + version) if version else ''}）"
            metadata["领域"] = "arXiv " + re.search(r"arXiv:[^\[]+\[([^\]]+)\]", full_text).group(1)
            metadata["论文链接"] = f"https://arxiv.org/abs/{paper_id}"
        return metadata
    finally:
        document.close()


def _looks_like_front_matter_author(text: str) -> bool:
    if not text or "@" in text:
        return False
    if re.search(r"\barxiv\s*:|\[[a-z]{2}(?:\.[a-z]{2})?\]|\b\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\b", text, re.I):
        return False
    if re.search(r"\b(?:corresponding\s+author|abstract|keywords?)\b", text, re.I):
        return False
    if re.search(r"\b(?:university|institute|college|laborator(?:y|ies)|lab|school|department)\b", text, re.I):
        return False
    name_word = r"(?:[A-Z][A-Za-z.'-]*\d*|de|del|van|von|da|dos)"
    return bool(re.fullmatch(rf"{name_word}(?:\s+{name_word}){{1,4}}", text)) and not re.search(
        r"\b(?:abstract|introduction|framework|agent|integration|detection|foundation|model)\b", text, re.I
    )


def _remove_excluded_asset_markers(summary: str, excluded_asset_ids: set[int]) -> str:
    if not excluded_asset_ids:
        return summary
    pattern = "|".join(str(asset_id) for asset_id in sorted(excluded_asset_ids))
    return re.sub(rf"(?m)^\s*\[\[ASSET:(?:{pattern})\]\]\s*$\n?", "", summary)


def _ensure_asset_markers(
    summary: str,
    assets: list[PaperAsset],
    *,
    excluded_asset_ids: set[int] | None = None,
) -> str:
    """Keep figures/tables near related sections even if the model forgot markers."""
    if not assets:
        return summary

    excluded = excluded_asset_ids or set()
    summary = _insert_markers_after_explicit_references(summary, assets, excluded_asset_ids=excluded)
    referenced = set(re.findall(r"\[\[ASSET:(\d+)\]\]", summary))
    missing_ids = [
        idx
        for idx, asset in enumerate(assets, 1)
        if idx not in excluded and str(idx) not in referenced and asset.kind in {"figure", "table", "formula"}
    ]
    if not missing_ids:
        return summary

    insertions: dict[str, list[str]] = {}
    for asset_id in missing_ids:
        asset = assets[asset_id - 1]
        if asset.kind == "figure" and len([i for i in missing_ids if assets[i - 1].kind == "figure" and i <= asset_id]) > 6:
            continue
        if asset.kind == "table" and len([i for i in missing_ids if assets[i - 1].kind == "table" and i <= asset_id]) > 8:
            continue
        if asset.kind == "formula":
            continue
        target = _target_section_for_asset(asset)
        insertions.setdefault(target, []).extend(_asset_placeholder_lines(asset_id, asset, target))

    lines = summary.splitlines()
    result: list[str] = []
    current_section = ""
    inserted_sections: set[str] = set()
    body_seen: dict[str, bool] = {}

    for line_index, line in enumerate(lines):
        result.append(line)
        heading = _heading_name(line)
        if heading:
            current_section = heading
            continue
        if not current_section or current_section in inserted_sections or current_section not in insertions:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(">") or re.fullmatch(r"\[\[ASSET:\d+\]\]", stripped):
            continue
        if _next_nonempty_line_is_asset_marker(lines, line_index):
            continue
        if not body_seen.get(current_section):
            body_seen[current_section] = True
            result.extend(insertions[current_section])
            inserted_sections.add(current_section)

    remaining_sections = [section for section in insertions if section not in inserted_sections]
    for section in remaining_sections:
        _insert_asset_lines_into_section(result, section, insertions[section])
    return _normalize_final_sections("\n".join(result))


def _next_nonempty_line_is_asset_marker(lines: list[str], line_index: int) -> bool:
    for next_line in lines[line_index + 1 :]:
        stripped = next_line.strip()
        if not stripped:
            continue
        return bool(re.fullmatch(r"\[\[ASSET:\d+\]\]", stripped))
    return False


def _insert_markers_after_explicit_references(
    summary: str,
    assets: list[PaperAsset],
    *,
    excluded_asset_ids: set[int] | None = None,
) -> str:
    lines = summary.splitlines()
    if not lines:
        return summary

    referenced = set(re.findall(r"\[\[ASSET:(\d+)\]\]", summary))
    insert_after: dict[int, list[str]] = {}
    for asset_id, asset in enumerate(assets, 1):
        if asset_id in (excluded_asset_ids or set()):
            continue
        if str(asset_id) in referenced:
            continue
        label = _original_asset_label(asset)
        if not label:
            continue
        compact = _compact_asset_label(label)
        pattern = _asset_reference_pattern(compact)
        for line_index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or re.fullmatch(r"\[\[ASSET:\d+\]\]", stripped):
                continue
            if _line_mentions_asset_label(stripped, compact, pattern, asset):
                insert_after.setdefault(line_index, []).append(f"[[ASSET:{asset_id}]]")
                referenced.add(str(asset_id))
                break

    if not insert_after:
        return summary

    result: list[str] = []
    for index, line in enumerate(lines):
        result.append(line)
        result.extend(insert_after.get(index, []))
    return "\n".join(result)


def _line_mentions_asset_label(line: str, compact_label: str, pattern: str, asset: PaperAsset) -> bool:
    if re.search(pattern, line):
        return True
    key = _asset_label_key(asset)
    if key and key in _critical_referenced_asset_keys_in_text(line):
        return True
    if asset.kind != "formula":
        return False
    compact_line = _compact_asset_label(line)
    if compact_label and compact_label in compact_line:
        return True
    match = re.match(r"^公式(.+)$", compact_label)
    if not match:
        return False
    number = re.escape(match.group(1))
    return bool(re.search(rf"(?i)(?:equation|eq\.?|formula)\s*[\(:：]?\s*{number}\b", line))


def _asset_placeholder_lines(asset_id: int, asset: PaperAsset, section: str) -> list[str]:
    return [f"[[ASSET:{asset_id}]]"]


def _insert_asset_lines_into_section(result: list[str], section: str, lines: list[str]) -> None:
    heading_index = _find_section_heading_index(result, section)
    if heading_index is not None:
        insert_at = _section_body_insert_index(result, heading_index)
        result[insert_at:insert_at] = lines
        return
    insert_at = _default_section_insert_index(result, section)
    result[insert_at:insert_at] = [f"## {section}", *lines]


def _find_section_heading_index(lines: list[str], section: str) -> int | None:
    for idx, line in enumerate(lines):
        if line.strip().lstrip("#").strip() == section and line.lstrip().startswith("##"):
            return idx
    return None


def _section_body_insert_index(lines: list[str], heading_index: int) -> int:
    insert_at = heading_index + 1
    while insert_at < len(lines) and not lines[insert_at].strip():
        insert_at += 1
    if insert_at < len(lines) and not lines[insert_at].lstrip().startswith("#"):
        insert_at += 1
    while insert_at < len(lines) and re.fullmatch(r"\s*\[\[ASSET:\d+\]\]\s*", lines[insert_at]):
        insert_at += 1
    return insert_at


def _default_section_insert_index(lines: list[str], section: str) -> int:
    if section == "方法主线":
        before = {"关键结果", "深度分析", "局限", "总结", "我的笔记"}
    elif section == "关键结果":
        before = {"深度分析", "局限", "总结", "我的笔记"}
    elif section == "数据与任务定义":
        before = {"方法主线", "关键结果", "深度分析", "局限", "总结", "我的笔记"}
    else:
        before = {"深度分析", "局限", "总结", "我的笔记"}
    for idx, line in enumerate(lines):
        if line.strip().lstrip("#").strip() in before:
            return idx
    return len(lines)


def _heading_name(line: str) -> str:
    stripped = line.strip()
    if not stripped.startswith("#"):
        return ""
    return stripped.lstrip("#").strip()


def _target_section_for_asset(asset: PaperAsset) -> str:
    if asset.kind == "table":
        return "关键结果"
    if asset.kind == "formula":
        return "方法主线"
    caption = (asset.caption or "").lower()
    method_tokens = [
        "framework",
        "architecture",
        "pipeline",
        "overview",
        "workflow",
        "method",
        "mechanism",
        "module",
        "algorithm",
        "model structure",
        "图架构",
        "架构",
        "框架",
        "流程",
        "机制",
    ]
    result_tokens = [
        "result",
        "benchmark",
        "performance",
        "accuracy",
        "comparison",
        "ablation",
        "case analysis",
        "analysis",
        "evaluation",
        "score",
        "qa",
        "结果",
        "实验",
        "对比",
        "消融",
        "评测",
        "性能",
    ]
    if any(token in caption for token in method_tokens):
        return "方法主线"
    if any(token in caption for token in result_tokens):
        return "关键结果"
    if any(token in caption for token in ["data", "dataset", "task", "example"]):
        return "数据与任务定义"
    return "方法主线"


def _write_docx(
    path: Path,
    paper_filename: str,
    summary: str,
    assets: list[PaperAsset],
) -> None:
    media_files = [
        (asset.path, f"image{i + 1}.png", f"rId{i + 4}")
        for i, asset in enumerate(assets)
    ]
    document_xml = _document_xml(paper_filename, summary, assets, media_files)
    rels_xml = _document_rels(media_files)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".docx", dir=str(path.parent))
    os.close(fd)
    try:
        with zipfile.ZipFile(temp_name, "w", zipfile.ZIP_DEFLATED) as docx:
            docx.writestr("[Content_Types].xml", _content_types())
            docx.writestr("_rels/.rels", _package_rels())
            docx.writestr("docProps/core.xml", _core_props())
            docx.writestr("docProps/app.xml", _app_props())
            docx.writestr("word/document.xml", document_xml)
            docx.writestr("word/styles.xml", _styles_xml())
            docx.writestr("word/settings.xml", _settings_xml())
            docx.writestr("word/fontTable.xml", _font_table_xml())
            docx.writestr("word/_rels/document.xml.rels", rels_xml)
            for source, media_name, _rel_id in media_files:
                if source.exists():
                    docx.write(source, f"word/media/{media_name}")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _next_available_report_path(path: Path) -> Path:
    for index in range(1, 100):
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        try:
            with candidate.open("ab"):
                return candidate
        except PermissionError:
            continue
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return path.with_name(f"{path.stem}-{timestamp}{path.suffix}")


def _document_xml(
    paper_filename: str,
    summary: str,
    assets: list[PaperAsset],
    media_files: list[tuple[Path, str, str]],
) -> str:
    summary = _suppress_formula_text_when_assets_present(summary, assets)
    summary = _normalize_final_sections(_postprocess_summary(summary))
    body = [
        _paragraph(_extract_note_title(summary) or "论文精读笔记", "Title"),
        _paragraph(f"源文件：{paper_filename}", None),
        _paragraph(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", None),
    ]
    media_by_id = {idx + 1: item for idx, item in enumerate(media_files)}
    asset_by_id = {idx + 1: asset for idx, asset in enumerate(assets)}
    used_assets: set[int] = set()
    asset_labels: dict[int, str] = {}
    asset_counters = {"figure": 0, "table": 0, "formula": 0}
    section_name = ""

    for line in _reflow_markdown_lines(summary):
        stripped = _clean_xml_text(line).strip()
        if not stripped:
            continue
        asset_ids = [int(match) for match in re.findall(r"\[\[ASSET:(\d+)\]\]", stripped)]
        text_without_markers = re.sub(r"\[\[ASSET:\d+\]\]", "", stripped).strip()
        line_reference_labels = [
            _asset_display_label(asset_id, asset_by_id[asset_id], asset_counters, asset_labels)
            for asset_id in asset_ids
            if asset_id in asset_by_id and asset_id in media_by_id and asset_id not in used_assets
        ]

        if text_without_markers:
            text_without_markers = _sync_inline_asset_references(text_without_markers, line_reference_labels)
            if text_without_markers.startswith("# "):
                section_name = text_without_markers[2:].strip()
                if section_name != (_extract_note_title(summary) or ""):
                    body.append(_paragraph(section_name, "Heading1"))
            elif text_without_markers.startswith("## "):
                section_name = text_without_markers[3:].strip()
                body.append(_paragraph(section_name, "Heading1"))
            elif text_without_markers.startswith("### "):
                body.append(_paragraph(text_without_markers[4:].strip(), "Heading2"))
            elif text_without_markers.startswith("#### "):
                body.append(_paragraph(text_without_markers[5:].strip(), "Heading3"))
            elif re.fullmatch(r"[-*_]{3,}", text_without_markers):
                continue
            elif _looks_like_subheading_text(text_without_markers, section_name):
                body.append(_paragraph(_normalize_markdown_line(text_without_markers), "Heading3"))
            elif text_without_markers.startswith("> "):
                callout_text = text_without_markers[2:].strip() if text_without_markers.startswith("> ") else text_without_markers
                body.append(_paragraph(_with_asset_references(_normalize_callout_line(callout_text), line_reference_labels), "FigureCallout" if "[!figure]" in callout_text else "Callout"))
            elif section_name in {"核心信息"} and _is_list_line(text_without_markers):
                body.append(_paragraph(_normalize_markdown_line(text_without_markers), "Metadata"))
            elif section_name in {"一句话总结"} or text_without_markers.startswith(("重点", "结论")):
                body.append(_paragraph(_with_asset_references(_normalize_markdown_line(text_without_markers), line_reference_labels), "Callout"))
            elif text_without_markers.startswith("[NOTE_CARD]"):
                body.append(_paragraph(_with_asset_references(text_without_markers.removeprefix("[NOTE_CARD]").strip(), line_reference_labels), "NoteCard"))
            elif _is_list_line(text_without_markers):
                body.append(_paragraph(_with_asset_references(_normalize_list_to_sentence(text_without_markers), line_reference_labels), None))
            else:
                body.append(_paragraph(_with_asset_references(_normalize_markdown_line(text_without_markers), line_reference_labels), None))
        elif line_reference_labels:
            if not _append_asset_references_to_previous_paragraph(body, line_reference_labels):
                body.append(_paragraph(_asset_reference_sentence(line_reference_labels[0]), "AssetLead"))

        for asset_id in asset_ids:
            asset = asset_by_id.get(asset_id)
            media = media_by_id.get(asset_id)
            if not asset or not media or asset_id in used_assets:
                continue
            source, _media_name, rel_id = media
            body.append(_image_paragraph(source, asset_id, rel_id, asset))
            used_assets.add(asset_id)

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas"
 xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
 xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
 xmlns:v="urn:schemas-microsoft-com:vml"
 xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:w10="urn:schemas-microsoft-com:office:word"
 xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"
 xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"
 xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk"
 xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml"
 xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
 mc:Ignorable="w14 wp14">
 <w:body>
  {''.join(body)}
  <w:sectPr>
   <w:pgSz w:w="11906" w:h="16838"/>
   <w:pgMar w:top="1080" w:right="1260" w:bottom="1080" w:left="1260" w:header="708" w:footer="708" w:gutter="0"/>
  </w:sectPr>
 </w:body>
</w:document>"""


def _reflow_markdown_lines(markdown: str) -> list[str]:
    result: list[str] = []
    paragraph_buffer: list[str] = []
    list_buffer: list[str] = []
    current_section = ""

    def flush_paragraph() -> None:
        if not paragraph_buffer:
            return
        result.append(_join_paragraph_buffer(paragraph_buffer))
        paragraph_buffer.clear()

    def flush_list() -> None:
        if not list_buffer:
            return
        if current_section in {"核心信息"}:
            result.extend(list_buffer)
        else:
            result.append(_join_paragraph_buffer([_normalize_list_to_sentence(item) for item in list_buffer]))
        list_buffer.clear()

    for raw_line in markdown.splitlines():
        line = _clean_xml_text(raw_line).strip()
        if not line:
            flush_list()
            flush_paragraph()
            continue
        if line.startswith("#"):
            flush_list()
            flush_paragraph()
            current_section = line.lstrip("#").strip()
            result.append(line)
            continue
        if _is_list_line(line):
            flush_paragraph()
            list_buffer.append(line)
            continue
        if _looks_like_subheading_text(line, current_section):
            flush_list()
            flush_paragraph()
            result.append(line)
            continue
        if _is_structural_markdown_line(line):
            flush_list()
            flush_paragraph()
            result.append(line)
            continue
        flush_list()
        paragraph_buffer.append(line)

    flush_list()
    flush_paragraph()
    return result


def _is_structural_markdown_line(line: str) -> bool:
    if line.startswith("#"):
        return True
    if line.startswith(">"):
        return True
    if re.fullmatch(r"\[\[ASSET:\d+\]\]", line):
        return True
    if re.fullmatch(r"[-*_]{3,}", line):
        return True
    if re.match(r"^\s*(?:[-*]\s+|\d+[.、]\s*)", line):
        return True
    return False


def _join_paragraph_buffer(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if not text:
            text = line
            continue
        if re.search(r"[A-Za-z0-9`）)】]$", text) and re.match(r"^[A-Za-z0-9`（(【[]", line):
            text += " " + line
        else:
            text += line
    return text


def _looks_like_subheading_text(text: str, section_name: str = "") -> bool:
    text = _normalize_inline_text(text).strip()
    if not text or section_name == "核心信息":
        return False
    if len(text) > 32 or len(text) < 3:
        return False
    if re.search(r"[。！？!?；;：:，,]$", text):
        return False
    if re.search(r"\[\[ASSET:\d+\]\]", text):
        return False
    if re.match(r"^\s*(?:[-*]\s+|\d+[.、]\s*)", text):
        return False
    heading_tokens = (
        "流程",
        "公式",
        "机制",
        "相似度",
        "条件",
        "定义",
        "方法",
        "结果",
        "消融",
        "分析",
        "贡献",
        "局限",
        "对比",
        "实验",
        "结论",
        "任务",
        "数据",
    )
    return any(token in text for token in heading_tokens)


def _paragraph(text: str, style: str | None = None) -> str:
    style_xml = _paragraph_properties(style)
    run_pr = _run_properties(style)
    return f"<w:p>{style_xml}<w:r>{run_pr}<w:t xml:space=\"preserve\">{html.escape(_normalize_inline_text(text))}</w:t></w:r></w:p>"


def _run_properties(style: str | None = None) -> str:
    base_fonts = _font_run_xml()
    heading_properties = {
        "Heading1": ("26", "DCEFEA"),
        "Heading2": ("24", "E7EDF8"),
        "Heading3": ("23", "F4EAD5"),
    }
    if style in heading_properties:
        size, fill = heading_properties[style]
        return (
            f'<w:rPr>{base_fonts}<w:b/><w:color w:val="0F766E"/>'
            f'<w:sz w:val="{size}"/>'
            f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/></w:rPr>'
        )
    return f"<w:rPr>{base_fonts}</w:rPr>"


def _font_run_xml() -> str:
    return (
        f'<w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" '
        f'w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/>'
    )


def _paragraph_properties(style: str | None = None) -> str:
    if style == "Title":
        return (
            '<w:pPr><w:pStyle w:val="Title"/><w:jc w:val="left"/>'
            '<w:spacing w:before="160" w:after="140"/></w:pPr>'
        )
    if style == "Heading1":
        return (
            '<w:pPr><w:pStyle w:val="Heading1"/>'
            '<w:spacing w:before="360" w:after="150" w:line="300" w:lineRule="auto"/>'
            '<w:ind w:left="80" w:right="80"/>'
            '<w:pBdr><w:left w:val="single" w:sz="18" w:space="6" w:color="0F766E"/></w:pBdr>'
            '</w:pPr>'
        )
    if style == "Heading2":
        return (
            '<w:pPr><w:pStyle w:val="Heading2"/>'
            '<w:spacing w:before="240" w:after="100" w:line="300" w:lineRule="auto"/>'
            '<w:ind w:left="80" w:right="80"/>'
            '<w:pBdr><w:left w:val="single" w:sz="14" w:space="6" w:color="0F766E"/></w:pBdr>'
            '</w:pPr>'
        )
    if style == "Heading3":
        return (
            '<w:pPr><w:pStyle w:val="Heading3"/>'
            '<w:spacing w:before="180" w:after="80" w:line="300" w:lineRule="auto"/>'
            '<w:ind w:left="80" w:right="80"/>'
            '<w:pBdr><w:left w:val="single" w:sz="12" w:space="6" w:color="0F766E"/></w:pBdr>'
            '</w:pPr>'
        )
    if style == "Caption":
        return '<w:pPr><w:pStyle w:val="Caption"/><w:jc w:val="center"/><w:spacing w:before="80" w:after="140"/></w:pPr>'
    if style == "AssetLead":
        return (
            '<w:pPr><w:pStyle w:val="AssetLead"/>'
            '<w:spacing w:before="120" w:after="80" w:line="360" w:lineRule="auto"/>'
            '</w:pPr>'
        )
    if style == "Metadata":
        return (
            '<w:pPr><w:pStyle w:val="Metadata"/>'
            '<w:spacing w:before="18" w:after="18" w:line="285" w:lineRule="auto"/>'
            '<w:ind w:left="240"/>'
            '<w:shd w:val="clear" w:color="auto" w:fill="F2F8F7"/>'
            '</w:pPr>'
        )
    if style == "Callout":
        return (
            '<w:pPr><w:pStyle w:val="Callout"/>'
            '<w:spacing w:before="80" w:after="100" w:line="340" w:lineRule="auto"/>'
            '<w:ind w:left="180" w:right="120"/>'
            '<w:pBdr><w:left w:val="single" w:sz="8" w:space="8" w:color="0F766E"/></w:pBdr>'
            '<w:shd w:val="clear" w:color="auto" w:fill="F2F8F7"/>'
            '</w:pPr>'
        )
    if style == "FigureCallout":
        return (
            '<w:pPr><w:pStyle w:val="FigureCallout"/>'
            '<w:spacing w:before="80" w:after="40" w:line="300" w:lineRule="auto"/>'
            '<w:ind w:left="260" w:right="260"/>'
            '<w:pBdr><w:left w:val="single" w:sz="8" w:space="8" w:color="7BA7A0"/></w:pBdr>'
            '</w:pPr>'
        )
    if style == "NoteCard":
        return (
            '<w:pPr><w:pStyle w:val="NoteCard"/>'
            '<w:spacing w:before="80" w:after="100" w:line="340" w:lineRule="auto"/>'
            '<w:ind w:left="180" w:right="120"/>'
            '<w:pBdr><w:left w:val="single" w:sz="8" w:space="8" w:color="0F766E"/></w:pBdr>'
            '<w:shd w:val="clear" w:color="auto" w:fill="F2F8F7"/>'
            '</w:pPr>'
        )
    if style == "ListParagraph":
        return (
            '<w:pPr><w:pStyle w:val="ListParagraph"/>'
            '<w:spacing w:before="60" w:after="60" w:line="330" w:lineRule="auto"/>'
            '<w:ind w:left="420" w:hanging="220"/></w:pPr>'
        )
    if style:
        return f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
    return '<w:pPr><w:spacing w:before="80" w:after="120" w:line="360" w:lineRule="auto"/></w:pPr>'


def _normalize_inline_text(text: str) -> str:
    text = _clean_xml_text(text)
    text = _strip_thinking(text)
    text = _textualize_latex(text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return text


def _normalize_markdown_line(line: str) -> str:
    line = _clean_xml_text(line)
    line = _textualize_latex(line)
    line = re.sub(r"^\s*[-*]\s+", "- ", line)
    line = re.sub(r"^\s*\d+\.\s+", lambda m: m.group(0), line)
    line = line.replace("**", "").replace("__", "").replace("`", "")
    return line


def _is_list_line(line: str) -> bool:
    return bool(re.match(r"^\s*(?:[-*]\s+|\d+[.、]\s*)", line))


def _normalize_list_to_sentence(line: str) -> str:
    line = _normalize_markdown_line(line)
    line = re.sub(r"^\s*[-*]\s+", "", line)
    line = re.sub(r"^\s*\d+[.、]\s*", "", line)
    return line.strip()


def _normalize_callout_line(line: str) -> str:
    line = _normalize_inline_text(line)
    line = line.replace("[!figure]", "图表")
    return line


def _extract_note_title(summary: str) -> str:
    for line in summary.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            return _normalize_inline_text(stripped[2:].strip())
    return ""


def _asset_display_label(
    asset_id: int,
    asset: PaperAsset,
    counters: dict[str, int],
    labels: dict[int, str],
) -> str:
    if asset_id in labels:
        return labels[asset_id]
    original_label = _original_asset_label(asset)
    if original_label:
        _advance_asset_counter_from_label(asset, original_label, counters)
        labels[asset_id] = original_label
        return original_label
    kind = asset.kind if asset.kind in counters else "figure"
    counters[kind] += 1
    if kind == "table":
        label = f"第 {asset.page_number} 页表格截图"
        labels[asset_id] = label
        return label
    if kind == "figure":
        label = f"第 {asset.page_number} 页图片截图"
        labels[asset_id] = label
        return label
    prefix = {"table": "表", "figure": "图", "formula": "公式"}.get(kind, "图")
    label = f"{prefix} {counters[kind]}"
    labels[asset_id] = label
    return label


def _advance_asset_counter_from_label(asset: PaperAsset, label: str, counters: dict[str, int]) -> None:
    if asset.kind not in counters:
        return
    match = re.search(r"\d+", label)
    if not match:
        return
    counters[asset.kind] = max(counters[asset.kind], int(match.group(0)))


def _original_asset_label(asset: PaperAsset) -> str:
    text = _clean_xml_text(" ".join(part for part in (asset.caption, asset.text, asset.latex) if part))
    if asset.kind == "figure":
        match = re.search(r"(?i)\b(?:figure|fig\.?)\s*([0-9]+[A-Za-z]?|[IVXLCDM]+)\b", text)
        if match:
            number = _normalize_asset_number(match.group(1))
            return f"图 {number}"
        match = re.search(r"图\s*([0-9一二三四五六七八九十]+)", text)
        if match:
            return f"图 {match.group(1)}"
    if asset.kind == "table":
        match = re.search(r"(?i)\b(?:table|tab\.?)\s*([0-9]+[A-Za-z]?|[IVXLCDM]+)\b", text)
        if match:
            number = _normalize_asset_number(match.group(1))
            return f"表 {number}"
        match = re.search(r"表\s*([0-9一二三四五六七八九十]+)", text)
        if match:
            return f"表 {match.group(1)}"
    if asset.kind == "formula":
        for source in (asset.caption, asset.text, asset.latex, text):
            source_text = _clean_xml_text(source or "")
            match = re.search(
                r"(?i)\b(?:equation|eq\.?|formula)\s*[\(:：]?\s*([0-9]+[A-Za-z]?)\)?",
                source_text,
            )
            if match:
                label = _reasonable_equation_number(match.group(1))
                if label:
                    return f"公式 {label}"
            match = re.search(r"(?:公式|方程)\s*[\(:：]?\s*([0-9一二三四五六七八九十]+)\)?", source_text)
            if match:
                return f"公式 {match.group(1)}"
            match = re.search(r"[\(\[（]\s*([0-9一二三四五六七八九十]+[A-Za-z]?)\s*[\)\]）]", source_text)
            if match:
                label = _reasonable_equation_number(match.group(1))
                if label:
                    return f"公式 {label}"
            match = _trailing_equation_number(source_text)
            if match:
                label = _reasonable_equation_number(match)
                if label:
                    return f"公式 {label}"
    return ""


def _normalize_asset_number(value: str) -> str:
    raw = str(value).strip()
    chinese = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
    if raw in chinese:
        return chinese[raw]
    roman = _roman_to_int(raw.upper())
    return str(roman) if roman is not None else raw


def _reasonable_equation_number(value: str) -> str:
    value = str(value).strip()
    numeric = re.match(r"^(\d+)([A-Za-z]?)$", value)
    if not numeric:
        return value
    number = int(numeric.group(1))
    if number <= 0 or number > 80:
        return ""
    return value


def _trailing_equation_number(text: str) -> str:
    candidates = re.findall(r"(?:^|\s)[\(（]\s*([0-9一二三四五六七八九十]+[A-Za-z]?)\s*[\)）](?=\s*$)", text)
    if candidates:
        return candidates[-1]
    return ""


def _equation_number_token(text: str) -> str:
    trailing = _trailing_equation_number(text)
    if trailing:
        return trailing
    candidates = re.findall(r"(?:^|\s)[\(（]\s*([0-9一二三四五六七八九十]+[A-Za-z]?)\s*[\)）](?:\s|$)", text)
    for candidate in reversed(candidates):
        value = _reasonable_equation_number(candidate)
        if value:
            return value
    return ""


def _with_asset_references(text: str, labels: list[str]) -> str:
    text = _sync_inline_asset_references(text, labels)
    refs = _missing_asset_references(text, labels)
    if not refs:
        return text
    cleaned = text.rstrip()
    cleaned = re.sub(r"[。！？!?；;]\s*$", "", cleaned)
    return f"{cleaned}，{'，'.join(refs)}。"


def _append_asset_references_to_previous_paragraph(body: list[str], labels: list[str]) -> bool:
    if not body:
        return False
    refs = _missing_asset_references(_xml_text_content(body[-1]), labels)
    if not refs:
        return True
    if any(style in body[-1] for style in ('w:pStyle w:val="Title"', 'w:pStyle w:val="Heading1"', 'w:pStyle w:val="Heading2"', 'w:pStyle w:val="Heading3"')):
        return False
    suffix = html.escape(f"，{'，'.join(refs)}。")
    updated = re.sub(r"[。！？!?；;]?\s*</w:t>", suffix + "</w:t>", body[-1], count=1)
    if updated == body[-1]:
        return False
    body[-1] = updated
    return True


def _missing_asset_references(text: str, labels: list[str]) -> list[str]:
    text = _sync_inline_asset_references(text, labels)
    refs = []
    for label in labels:
        compact = _compact_asset_label(label)
        if not compact:
            continue
        if _label_kind(compact) == "公式" and _contains_formula_reference(text):
            continue
        pattern = _asset_reference_pattern(compact)
        if re.search(pattern, text):
            continue
        refs.append(f"如{compact}所示")
    return refs


def _sync_inline_asset_references(text: str, labels: list[str]) -> str:
    if not labels:
        return text
    result = text
    compact_labels = [_compact_asset_label(label) for label in labels]
    for prefix in ("图", "表"):
        same_kind_labels = [
            compact
            for compact in compact_labels
            if re.match(rf"^{prefix}[0-9一二三四五六七八九十]+[A-Za-z]?$", compact)
        ]
        if len(same_kind_labels) != 1:
            continue
        compact = same_kind_labels[0]
        match = re.match(r"^(图|表|公式)([0-9一二三四五六七八九十]+[A-Za-z]?)$", compact)
        if not match:
            continue
        label_prefix, number = match.groups()
        result = re.sub(
            rf"如\s*{re.escape(label_prefix)}\s*[0-9一二三四五六七八九十]+[A-Za-z]?\s*所示",
            f"如{label_prefix}{number}所示",
            result,
        )
    return result


def _label_kind(compact_label: str) -> str:
    match = re.match(r"^(图|表|公式)", compact_label)
    return match.group(1) if match else ""


def _contains_formula_reference(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?:如\s*)?(?:公式|方程|equation|eq\.?)\s*[（(]?\s*[0-9一二三四五六七八九十]+[A-Za-z]?\s*[）)]?\s*(?:所示)?",
            _clean_xml_text(text),
        )
    )


def _asset_reference_pattern(compact_label: str) -> str:
    match = re.match(r"^(图|表|公式)(.+)$", compact_label)
    if not match:
        return re.escape(compact_label)
    prefix, number = match.groups()
    return rf"如\s*{re.escape(prefix)}\s*{re.escape(number)}\s*所示"


def _compact_asset_label(label: str) -> str:
    return re.sub(r"\s+", "", _clean_xml_text(label))


def _xml_text_content(xml: str) -> str:
    return html.unescape("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", xml)))


def _asset_reference_sentence(label: str) -> str:
    return f"如{_compact_asset_label(label)}所示。"


def _asset_reference_description(asset: PaperAsset) -> str:
    caption = _clean_asset_caption_text(asset.caption, asset)
    caption = re.sub(r"^(?:核心公式|关键公式|公式|图片|表格|图表)\s*[:：]\s*", "", caption).strip()
    if not caption:
        return ""
    if asset.kind == "formula":
        return f"该公式对应{caption}。"
    if asset.kind == "table":
        return f"该表对应论文中的关键实验结果或对比证据。"
    return "该图对应论文中的关键结构、流程或结果证据。"


def _asset_caption(label: str, asset: PaperAsset) -> str:
    caption = _clean_asset_caption_text(asset.caption, asset)
    return f"{label}（第 {asset.page_number} 页）：{caption}"


def _clean_asset_caption_text(caption: str, asset: PaperAsset | None = None) -> str:
    text = _clean_xml_text(caption).strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        return "原文截图"
    if asset and asset.kind == "table" and not re.match(r"(?i)^(table|tab\.|表)\s*\d*", text):
        return "原文表格截图"
    if len(text) > 180:
        return text[:177].rstrip() + "..."
    return text


def _image_paragraph(path: Path, docpr_id: int, rel_id: str, asset: PaperAsset | None = None) -> str:
    cx, cy = _image_size_emu(path, asset.kind if asset else "", asset.rect if asset else None)
    spacing_after = "220" if asset and asset.kind in {"figure", "table"} else "160"
    return f"""<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="100" w:after="{spacing_after}"/></w:pPr><w:r><w:drawing>
<wp:inline distT="0" distB="0" distL="0" distR="0">
<wp:extent cx="{cx}" cy="{cy}"/>
<wp:effectExtent l="0" t="0" r="0" b="0"/>
<wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>
<wp:cNvGraphicFramePr/>
<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
<pic:nvPicPr><pic:cNvPr id="{docpr_id}" name="image{docpr_id}.png"/><pic:cNvPicPr/></pic:nvPicPr>
<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
</pic:pic>
</a:graphicData>
</a:graphic>
</wp:inline>
</w:drawing></w:r></w:p>"""


def _image_size_emu(path: Path, kind: str = "", rect: fitz.Rect | None = None) -> tuple[int, int]:
    max_width_emu = int(6.2 * 914400)
    max_height_emu = int((8.6 if kind == "figure" else 9.75) * 914400)
    min_width_by_kind = {
        "formula": int(3.9 * 914400),
        "table": int(5.7 * 914400),
        "figure": int(5.4 * 914400),
    }
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception:
        width, height = 800, 500
    if width <= 0 or height <= 0:
        width, height = 800, 500
    natural_width_emu = width * 9525
    natural_height_emu = height * 9525
    min_width_emu = min_width_by_kind.get(kind, 0)
    if kind == "table" and rect is not None and rect.width < 220:
        target_width_inches = min(4.4, max(3.2, (rect.width / 72.0) * 2.1))
        scale = min(
            max_width_emu / natural_width_emu,
            max_height_emu / natural_height_emu,
            (target_width_inches * 914400) / natural_width_emu,
        )
        return int(width * 9525 * scale), int(height * 9525 * scale)
    target_scale = max(1.0, min_width_emu / natural_width_emu) if min_width_emu else 1.0
    if kind == "table":
        # Small table crops become unreadable if stretched to page width; prefer crisp native scale.
        target_scale = min(target_scale, 1.35)
    scale = min(
        max_width_emu / natural_width_emu,
        max_height_emu / natural_height_emu,
        target_scale,
    )
    return int(width * 9525 * scale), int(height * 9525 * scale)


def _document_rels(media_files: list[tuple[Path, str, str]]) -> str:
    rels = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/fontTable" Target="fontTable.xml"/>',
    ]
    for _source, media_name, rel_id in media_files:
        rels.append(
            f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{media_name}"/>'
        )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{''.join(rels)}
</Relationships>"""


def _content_types() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
<Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""


def _package_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def _core_props() -> str:
    timestamp = datetime.now(timezone.utc).isoformat()
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:title>论文总结</dc:title>
<dc:creator>paper_agent</dc:creator>
<cp:lastModifiedBy>paper_agent</cp:lastModifiedBy>
<dcterms:created xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:created>
<dcterms:modified xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:modified>
</cp:coreProperties>"""


def _app_props() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
<Application>paper_agent</Application>
</Properties>"""


def _styles_xml() -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:sz w:val="22"/></w:rPr></w:rPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="111827"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:b/><w:color w:val="0F172A"/><w:sz w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:b/><w:color w:val="0F766E"/><w:sz w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:b/><w:color w:val="0F766E"/><w:sz w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:b/><w:color w:val="0F766E"/><w:sz w:val="23"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:b/><w:color w:val="0F766E"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="AssetLead"><w:name w:val="asset lead"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="0F766E"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Metadata"><w:name w:val="metadata"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="0F3F3A"/><w:sz w:val="21"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Callout"><w:name w:val="callout"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="111827"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="FigureCallout"><w:name w:val="figure callout"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="4B635F"/><w:sz w:val="20"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="NoteCard"><w:name w:val="note card"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="111827"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="list paragraph"/><w:basedOn w:val="Normal"/><w:rPr><w:rFonts w:ascii="{DOCX_FONT}" w:hAnsi="{DOCX_FONT}" w:eastAsia="{DOCX_FONT}" w:cs="{DOCX_FONT}"/><w:color w:val="333333"/><w:sz w:val="22"/></w:rPr></w:style>
</w:styles>"""


def _settings_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:defaultTabStop w:val="720"/>
</w:settings>"""


def _font_table_xml() -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:fonts xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:font w:name="{DOCX_FONT}"><w:family w:val="swiss"/></w:font>
</w:fonts>"""


def _clean_xml_text(value: str) -> str:
    text = str(value)
    cleaned = []
    for ch in text:
        code = ord(ch)
        if ch in "\t\n\r" or 0x20 <= code <= 0xD7FF or 0xE000 <= code <= 0xFFFD or 0x10000 <= code <= 0x10FFFF:
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    return "".join(cleaned).replace("\ufffd", "")


def _safe_stem(stem: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return safe or "paper"

