from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fitz
from PIL import Image

from paper_agent.agents.contracts import PaperAgentRole
from paper_agent.harness import PaperWorkflow, PaperWorkflowContext, PaperWorkflowNode
from paper_agent.schemas.evidence import EvidenceMap
from paper_agent.schemas.findings import Finding
from paper_agent.evaluation.visual_validation import VisualMeasurements
from paper_agent.paper_summary import (
    GenerateReport,
    CorrectionMemory,
    PaperAsset,
    TextLine,
    _asset_display_label,
    _add_guard_failures_to_verification,
    _asset_context,
    _apply_verifier_patch_suggestions,
    _align_referenced_formula_assets,
    _adaptive_visual_recapture,
    _attach_claims_to_grounding_map,
    _build_prompt_patches,
    _build_grounding_map,
    _build_asset_candidate_pool,
    _build_knowledge_graph,
    _caption_is_figure,
    _caption_is_table,
    _merge_fragmented_table_caption_lines,
    _expand_composite_table_rect,
    _expanded_captioned_figure_body_rect,
    _caption_row_starts_adjacent_visual,
    _caption_text_and_rect,
    _completion_content,
    _compile_report_asset_references,
    _capture_formula_asset_by_number,
    _capture_missing_asset_by_label,
    _asset_guard,
    _border_enclosed_table_rect_for_caption,
    _assert_report_ready_for_docx,
    _correction_memory_context,
    _deduplicate_assets,
    _deduplicate_formula_evidence_disclosures,
    _document_xml,
    _drop_assets_and_rewrite_markers,
    _evidence_guard,
    _ensure_asset_markers,
    _ensure_chinese_report_title,
    _ensure_formula_evidence_disclosure,
    _ensure_key_formula_markers,
    _ensure_primary_result_table_marker,
    _enrich_core_info_from_pdf,
    _ensure_required_report_sections,
    _enforce_core_original_title,
    _extract_abstract_from_text,
    _extract_front_matter_metadata,
    _extract_title_from_pdf,
    _fallback_visual_rect_for_caption,
    _extract_verifiable_claims,
    _format_guard,
    _contains_process_preface,
    _formula_anchor_score,
    _formula_candidate_is_noise,
    _formula_block_text,
    _formula_clip_rect,
    _numbered_formula_clip,
    _formula_column_bounds,
    _formula_asset_number,
    _extract_formula_candidates,
    _load_correction_memories,
    _looks_like_author_or_affiliation,
    _expand_table_rect_to_borders,
    _figure_caption_continuation_is_body_text,
    _graphic_region_is_page_artifact,
    _image_size_emu,
    _isolate_stacked_table_rect,
    _is_critical_asset,
    _is_formula_continuation_line,
    _line_is_front_matter_or_body_before_figure,
    _local_visual_asset_issues,
    _memory_guard,
    _postprocess_summary,
    _quarantine_recoverable_visual_failures,
    _missing_asset_references,
    _normalize_final_sections,
    _normalize_inline_text,
    _original_asset_label,
    _paragraph,
    _page_text_lines,
    _reflow_markdown_lines,
    _stream_request_allows_partial_content,
    _prompt_patch_context,
    _section_body,
    _parse_verification_result,
    _parse_visual_asset_guard_response,
    _verification_format_warning,
    _verification_for_targeted_guard_recheck,
    _resolve_codex_config,
    _row_is_prose_after_table,
    _row_looks_table_section_label,
    _row_looks_table_like,
    _report_substance_issues,
    _report_draft_contract_errors,
    _report_rewrite_is_safe,
    _report_section_repair_is_safe,
    _replace_report_section_body,
    _substance_issue_sections,
    _critical_referenced_asset_keys_in_text,
    _critical_referenced_asset_keys,
    _critical_asset_key_map,
    _remove_mismatched_asset_markers,
    _rewrite_asset_markers_after_asset_mutation,
    _recapture_critical_visual_assets,
    _sync_inline_asset_references,
    _subsection_body,
    _suppress_formula_text_when_assets_present,
    _styles_xml,
    _table_rect_for_caption,
    _tighten_table_rect_to_borders,
    _trim_formula_edge_fragments,
    _visual_rect_for_caption,
    _visual_rect_for_caption_direction,
    _visual_asset_guard,
    _visual_asset_measurements,
    _visual_model_issue_has_independent_support,
    _visual_caption_identity,
    _visual_guard_assets_to_check,
    _visual_asset_failure_ids,
    _verification_should_block_report,
    _with_asset_references,
    _run_harness_guards,
    get_self_improving_prompt_patches,
    record_summary_correction,
    summarize_paper,
    VerificationResult,
    GuardResult,
)


def line(text: str, x0: float, y0: float, x1: float, y1: float) -> TextLine:
    return TextLine(text=text, rect=fitz.Rect(x0, y0, x1, y1))


def _valid_test_summary() -> str:
    return """# Test

## 核心信息
- 标题: Test Paper
- 中文标题: 测试论文
- 领域: 图像恢复

## 摘要
这是一份用于测试 Word 生成链路的完整中文论文报告。报告用足够长的中文自然段描述论文的问题、方法和实验结论，避免被质量门误判为英文原文或残缺报告。该测试文本不追求真实论文结论，只用于验证文档、sidecar 和结构化产物能够稳定写出。

## 背景与问题
图像恢复任务通常需要在低分辨率、噪声、压缩伪影和模糊等退化条件下恢复清晰图像。已有方法如果只针对单一退化训练，遇到真实场景中的混合退化时容易泛化不足。论文类报告需要先说明任务为什么重要，再解释方法针对哪些具体问题给出设计。
对于工程使用者来说，背景章节还要解释输入数据的退化来源、输出质量的评价方式，以及为什么单纯提高模型规模不能自动解决泛化问题。这个测试段落刻意写得更完整，用来覆盖真实报告中背景说明的最低信息量。

## 创新点
测试报告模拟一种面向复杂输入的多阶段方法：先识别输入条件，再选择合适模块处理，最后通过实验比较验证效果。创新点不写成空泛口号，而是说明每个设计环节解决什么问题、为什么影响最终输出质量。

## 一句话总结
这篇测试报告验证 PaperAgent 能生成结构完整、中文内容充足、可写入 Word 的论文精读文档。

## 方法主线
### 机制流程
方法流程可以概括为三步：第一步分析输入样本和任务边界，第二步选择合适的处理模块并组织执行顺序，第三步根据输出质量和实验指标判断改进是否有效。这个过程强调从输入到输出的可解释链路，而不是只给出一个黑盒结论。

### 关键公式
测试文本不插入真实公式，但保留对关键机制的中文解释位置。真实报告中这里应解释论文最重要的公式、变量含义和工程作用，避免只堆公式截图而不说明含义。

## 关键结果
关键结果章节需要概括主要实验现象、对比对象和评价指标。测试报告说明，完整 Word 输出应包含足够中文正文、必要标题、图表引用位置和 sidecar 文件，避免因为缺少章节、正文过短或英文未整理而被质量门拦截。

## 深度分析
深度分析部分关注证据强度、方法假设和边界条件。对于真实论文，应说明哪些结论由实验直接支持，哪些现象仍需要更多数据或消融验证。测试报告在这里提供足够长的中文段落，用来验证生成器不会把空泛模板当作高质量内容。

## 局限
测试报告的局限在于它不是一篇真实论文的科学结论，只能用于覆盖文档生成逻辑。真实报告还需要结合论文原文、图表、公式和实验表格判断方法适用范围、复杂度、数据边界和泛化能力。

## 总结
总体来看，这份测试报告用于验证从 Markdown 到 Word 的完整链路，包括结构检查、正文长度检查、知识图谱 sidecar、verification sidecar 和 trace 文件写入。它强调报告必须包含可读中文内容，不能用模板句或英文原文填充关键章节。
"""


class DummyWorkflowNode(PaperWorkflowNode):
    def __init__(self, name: str, depends_on: tuple[str, ...] = ()):
        self.name = name
        self.depends_on = depends_on

    def run(self, context: PaperWorkflowContext) -> None:
        context.chunk_notes.append(self.name)


class FinishWorkflowNode(PaperWorkflowNode):
    name = "Finish"

    def run(self, context: PaperWorkflowContext) -> None:
        context.docx_path = Path("custom-summary.docx")


def workflow_context() -> PaperWorkflowContext:
    return PaperWorkflowContext(
        input_path="paper.pdf",
        output_dir=Path("."),
        pages=None,
        summary_language="中文",
        codex_envs={},
        max_assets=0,
    )


def test_paper_workflow_runs_nodes_by_dependency():
    workflow = PaperWorkflow(
        [
            DummyWorkflowNode("GenerateReport", ("VerifyClaims",)),
            DummyWorkflowNode("VerifyClaims", ("ExtractMethods",)),
            DummyWorkflowNode("ExtractMethods", ("SummarizeContribution",)),
            DummyWorkflowNode("SummarizeContribution", ("ExtractSections",)),
            DummyWorkflowNode("ExtractSections", ("ParsePaper",)),
            DummyWorkflowNode("ParsePaper", ("PreparePaper",)),
            DummyWorkflowNode("PreparePaper"),
        ]
    )
    context = workflow.run(workflow_context())

    assert context.chunk_notes == [
        "PreparePaper",
        "ParsePaper",
        "ExtractSections",
        "SummarizeContribution",
        "ExtractMethods",
        "VerifyClaims",
        "GenerateReport",
    ]
    assert [item["agent"] for item in context.agent_trace] == [PaperAgentRole.EXTRACTOR.value] * 7
    assert [item["status"] for item in context.agent_trace] == ["success"] * 7
    assert set(context.node_results) == {
        "PreparePaper",
        "ParsePaper",
        "ExtractSections",
        "SummarizeContribution",
        "ExtractMethods",
        "VerifyClaims",
        "GenerateReport",
    }


def test_default_workflow_declares_multi_agent_roles():
    workflow = PaperWorkflow.default()
    roles = {name: node.agent_role for name, node in workflow.nodes.items()}

    assert roles["PreparePaper"] == PaperAgentRole.READER
    assert roles["ParsePaper"] == PaperAgentRole.READER
    assert roles["ExtractSections"] == PaperAgentRole.EXTRACTOR
    assert roles["SummarizeContribution"] == PaperAgentRole.SYNTHESIZER
    assert roles["ExtractMethods"] == PaperAgentRole.SYNTHESIZER
    assert roles["VerifyClaims"] == PaperAgentRole.CRITIC
    assert roles["ReviseReport"] == PaperAgentRole.CRITIC
    assert roles["GenerateReport"] == PaperAgentRole.SYNTHESIZER


def test_paper_workflow_rejects_cycles():
    workflow = PaperWorkflow(
        [
            DummyWorkflowNode("A", ("B",)),
            DummyWorkflowNode("B", ("A",)),
        ]
    )

    try:
        workflow.run(workflow_context())
    except ValueError as exc:
        assert "cyclic" in str(exc)
    else:
        raise AssertionError("Expected cyclic workflow to fail")


def test_summarize_paper_accepts_custom_workflow():
    result = summarize_paper(
        "paper.pdf",
        Path("."),
        workflow=PaperWorkflow([FinishWorkflowNode()]),
    )

    assert result == "custom-summary.docx"


def test_summarize_paper_raises_when_verifier_blocks_report():
    class BlockedWorkflow:
        def run(self, context):
            context.output = Path(context.output_dir)
            context.output.mkdir(parents=True, exist_ok=True)
            context.verification_failed_path = context.output / "paper-verification-failed.md"
            context.verification_failed_path.write_text("blocked", encoding="utf-8")
            return context

    with TemporaryDirectory() as tmp:
        try:
            summarize_paper("paper.pdf", Path(tmp), workflow=BlockedWorkflow())
        except RuntimeError as exc:
            message = str(exc)
        else:
            raise AssertionError("Expected blocked verification to raise")

    assert "Verifier Agent 未通过" in message
    assert "verification-failed.md" in message


def test_generate_report_writes_knowledge_graph_sidecar():
    with TemporaryDirectory() as tmp:
        context = workflow_context()
        context.output = Path(tmp)
        context.source_path = Path("paper.pdf")
        context.paper_name = "paper"
        context.paper_url = "https://example.test/translation/paper.pdf"
        context.summary = _valid_test_summary()
        context.knowledge_graph = {
            "nodes": [{"id": "paper:paper", "label": "Paper", "type": "paper", "source_section": ""}],
            "edges": [],
        }
        context.agent_trace = [{"agent": "Reader", "node": "ParsePaper"}]

        GenerateReport().run(context)

        assert context.docx_path and context.docx_path.exists()
        assert context.trace_path and context.trace_path.exists()
        assert context.grounding_map_path and context.grounding_map_path.exists()
        assert context.verification_path and context.verification_path.exists()
        assert context.knowledge_graph_path and context.knowledge_graph_path.exists()
        trace_text = context.trace_path.read_text(encoding="utf-8")
        grounding_text = context.grounding_map_path.read_text(encoding="utf-8")
        verification_text = context.verification_path.read_text(encoding="utf-8")
        graph_text = context.knowledge_graph_path.read_text(encoding="utf-8")
        assert "run_id" in trace_text
        assert "grounding_map" in grounding_text
        assert "verification" in verification_text
        assert "guards" in verification_text
        assert "paper:paper" in graph_text
        assert "agent_trace" in graph_text
        assert "- 论文链接: https://example.test/translation/paper.pdf" in context.summary_markdown_path.read_text(encoding="utf-8")


def test_correction_memory_records_and_loads_by_paper_id():
    with TemporaryDirectory() as tmp:
        memory_path = Path(tmp) / "corrections.jsonl"
        record_summary_correction(
            "Paper A",
            "把图4写成表2",
            "图表引用必须按原始 caption 类型",
            note="不要让无 caption 图伪装成表格编号",
            category="asset_reference",
            confidence=0.9,
            memory_path=memory_path,
        )
        record_summary_correction(
            "Paper B",
            "摘要漏掉右栏",
            "双栏摘要要按阅读顺序拼接",
            memory_path=memory_path,
        )

        memories = _load_correction_memories("Paper A", memory_path=memory_path)
        context = _correction_memory_context(memories)

        assert len(memories) == 1
        assert memories[0].scope == "paper"
        assert memories[0].confidence == 0.9
        assert "图表引用" in context
        assert "无 caption 图" in context


def test_memory_guard_warns_about_global_low_confidence_rules():
    memories = [
        CorrectionMemory(
            "global",
            "错误规则",
            "低置信度规则",
            category="asset_reference",
            scope="global",
            confidence=0.2,
        )
    ]
    result = _memory_guard(memories)

    assert result.status == "warning"
    assert result.metrics["global_memory_count"] == 1
    assert result.metrics["low_confidence_count"] == 1


def test_self_improving_prompt_patches_route_feedback_by_target():
    with TemporaryDirectory() as tmp:
        memory_path = Path(tmp) / "corrections.jsonl"
        record_summary_correction(
            "Paper A",
            "公式13解释后又写成公式2所示",
            "公式编号必须保持和原文一致",
            category="verification",
            memory_path=memory_path,
        )
        record_summary_correction(
            "Paper A",
            "双栏摘要只抽取了左栏",
            "分页或双栏摘要要按阅读顺序完整拼接",
            category="extraction",
            memory_path=memory_path,
        )
        record_summary_correction(
            "Paper A",
            "方法主线小标题背景太长",
            "小标题只包裹文字，不要拉满整行",
            category="summarization",
            memory_path=memory_path,
        )

        memories = _load_correction_memories("Paper A", memory_path=memory_path)
        patches = _build_prompt_patches(memories)
        extraction_context = _prompt_patch_context(patches, "extraction")
        summary_context = _prompt_patch_context(patches, "summarization")
        evaluation_context = _prompt_patch_context(patches, "evaluation")
        public_context = get_self_improving_prompt_patches("Paper A", memory_path=memory_path)

        assert "双栏摘要" in extraction_context
        assert "方法主线" in summary_context
        assert "公式13" in evaluation_context
        assert set(public_context) == {"extraction", "summarization", "evaluation"}


def test_verifier_claim_extraction_classifies_method_and_contribution():
    summary = """# Test

## 创新点
论文提出一个新的检索增强训练框架，用于减少多轮工具调用中的失败噪声。

## 方法主线
### 机制流程
模型先生成搜索动作，再根据工具返回结果更新视觉上下文。

## 摘要
这里不应该被抽取为 claim。
"""

    claims = _extract_verifiable_claims(summary)

    assert any(claim["type"] == "contribution" for claim in claims)
    assert any(claim["type"] == "method" for claim in claims)
    assert all("摘要" not in claim["section"] for claim in claims)


def test_grounding_map_extracts_paper_sections():
    paper_text = """[Page 1]
1 Introduction
This paper studies multimodal search agents and explains the motivation for reliable evidence grounding.

2 Method
Our method builds a tool-using agent with retrieval, OCR, and image enhancement actions during training.

3 Experiments
Experiments compare the agent on multimodal QA benchmarks and ablation studies.
"""

    grounding_map = _build_grounding_map(paper_text)

    assert isinstance(grounding_map, EvidenceMap)
    assert grounding_map["intro"][0]["section_id"] == "1"
    assert grounding_map["method"][0]["section_id"] == "2"
    assert grounding_map["experiments"][0]["section_id"] == "3"
    assert grounding_map["evidence"][0]["id"].startswith("evidence-intro")


def test_grounding_map_attaches_claim_source_section():
    grounding_map = {
        "intro": [{"section_id": "1", "title": "Introduction", "text": "motivation and background"}],
        "method": [{"section_id": "2", "title": "Method", "text": "retrieval OCR image enhancement actions during training"}],
        "experiments": [{"section_id": "3", "title": "Experiments", "text": "benchmark ablation accuracy"}],
        "claims": [],
    }
    claims = [
        {
            "section": "方法主线",
            "type": "method",
            "claim": "模型使用 retrieval、OCR 和 image enhancement actions 完成训练。",
        }
    ]

    grounded = _attach_claims_to_grounding_map(grounding_map, claims)

    assert grounded["claims"][0]["source_section"] == "2"
    assert grounded["claims"][0]["source_title"] == "Method"
    assert grounded["claims"][0]["evidence_ids"]
    assert grounded["claim_groundings"][0]["evidence_ids"] == grounded["claims"][0]["evidence_ids"]


def test_evidence_guard_fails_ungrounded_claims():
    result = _evidence_guard(
        {
            "claims": [
                {"claim": "模型显著提升所有数据集表现", "core": True, "evidence_ids": []},
                {"claim": "方法使用 OCR", "core": True, "evidence_ids": ["evidence-method-2"]},
                {"claim": "非核心背景描述", "core": False, "evidence_ids": []},
            ]
        }
    )

    assert result.status == "failed"
    assert result.metrics["ungrounded_count"] == 1
    assert "evidence_ids" in result.errors[0]


def test_asset_guard_fails_invalid_and_mismatched_assets():
    assets = [PaperAsset("figure", 1, Path("figure.png"), "Figure 2. Trend")]
    invalid = _asset_guard("如表2所示。\n[[ASSET:1]]\n[[ASSET:9]]", assets)

    assert invalid.status == "failed"
    assert any("kind mismatch" in error for error in invalid.errors)
    assert any("not in asset manifest" in error for error in invalid.errors)


def test_asset_guard_ignores_distant_reference_text_for_formula_marker():
    assets = [PaperAsset("formula", 1, Path("formula.png"), "关键公式截图：normalized advantage")]
    summary = """如表3所示，训练配置保持一致。

对 `k` 个 response 的 reward 做归一化，得到 normalized advantage。
[[ASSET:1]]"""

    result = _asset_guard(summary, assets)

    assert result.status == "passed"


def test_asset_guard_accepts_table_reference_with_nearby_figure_position_text():
    assets = [PaperAsset("table", 1, Path("table.png"), "Table 1. Performance comparison")]
    summary = """第1页表格截图位于图1附近，包含 32MB Constraint、Ours/µVLM、RFNet、InceptionNet、ResNet-50。
[[ASSET:1]]"""

    result = _asset_guard(summary, assets)

    assert result.status == "passed"


def test_asset_guard_still_fails_adjacent_reference_kind_mismatch():
    assets = [PaperAsset("formula", 1, Path("formula.png"), "关键公式截图：normalized advantage")]

    result = _asset_guard("如图3所示。\n[[ASSET:1]]", assets)

    assert result.status == "failed"
    assert any("kind mismatch" in error for error in result.errors)


def test_asset_guard_fails_when_critical_table_reference_has_no_marker():
    assets = [PaperAsset("table", 1, Path("table1.png"), "Table 1. Main results")]

    result = _asset_guard("表1汇总了主要实验结果。", assets)

    assert result.status == "failed"
    assert any("表1" in error and "missing screenshot marker" in error for error in result.errors)
    assert result.findings[0].reason_code == "missing_asset_marker"


def test_asset_guard_fails_when_critical_reference_missing_from_manifest():
    assets = [PaperAsset("table", 1, Path("table1.png"), "Table 1. Main results")]

    result = _asset_guard("表2展示了消融结果。", assets)

    assert result.status == "failed"
    assert any("表2" in error and "missing from asset manifest" in error for error in result.errors)
    assert result.findings[0].reason_code == "missing_critical_asset"


def test_asset_guard_ignores_layout_hint_for_missing_critical_figure():
    assets = [PaperAsset("table", 1, Path("table1.png"), "Table 1. Main results")]

    result = _asset_guard("表1截图位于图1附近。\n[[ASSET:1]]", assets)

    assert result.status == "passed"


def test_asset_guard_does_not_treat_table_10_as_table_1():
    result = _asset_guard("表10给出了补充实验。", [])

    assert result.status == "passed"


def test_mismatched_formula_marker_is_removed_from_generic_problem_text():
    assets = [PaperAsset("formula", 3, Path("formula.png"), "Formula screenshot")]
    summary = (
        "## 方法主线\n"
        "在问题定义中，论文将复杂图像恢复描述为包含多个 restoration tools 的工具库。\n"
        "[[ASSET:1]]\n"
        "训练部分采用 actor-critic 思路。\n"
    )

    result = _remove_mismatched_asset_markers(summary, assets)

    assert "[[ASSET:1]]" not in result
    assert "actor-critic" in result


def test_harness_guards_report_coverage_warnings():
    guards = _run_harness_guards(
        "# Title\n\n## 摘要\n内容。\n",
        {"intro": [], "method": [{"section_id": "2", "title": "Method", "text": "method"}], "experiments": [], "claims": []},
        [],
        "Title",
        [],
    )
    by_name = {guard.name: guard for guard in guards}

    assert by_name["Coverage Guard"].status == "warning"
    assert any("方法" in warning or "method" in warning for warning in by_name["Coverage Guard"].warnings)


def test_postprocess_strips_model_process_preface_before_report():
    summary = _postprocess_summary(
        "我先把分段笔记去重、纠错并整合成完整 Markdown。\n\n"
        "# 论文精读笔记\n\n"
        "## 核心信息\n正文"
    )

    assert summary.startswith("# 论文精读笔记")
    assert "我先把分段笔记" not in summary


def test_format_guard_blocks_incomplete_report_and_process_preface():
    result = _format_guard(
        "我先把分段笔记去重、纠错并整合成完整 Markdown。\n\n"
        "# 论文精读笔记\n\n"
        "## 方法主线\n如图2所示。\n[[ASSET:1]]"
    )

    assert result.status == "failed"
    assert any("model process preface" in error for error in result.errors)
    assert any("missing required section" in error for error in result.errors)
    assert any("required section is too short: 方法主线" in error for error in result.errors)


def test_format_guard_does_not_treat_processing_in_affiliation_as_process_preface():
    summary = (
        "# 论文精读笔记\n\n"
        "## 核心信息\n"
        "- 原文标题: Example Paper\n"
        "- 机构: Guangdong Key Laboratory of Intelligent Information Processing, Shenzhen University\n"
    )

    assert not _contains_process_preface(summary)


def test_format_guard_does_not_mark_parent_section_empty_when_it_has_children():
    result = _format_guard(
        "## 核心信息\n- 标题: Test\n\n"
        "## 摘要\n这是一段足够长的摘要，用来描述论文提出的问题、方法和实验结论，避免被误判为空章节。\n\n"
        "## 背景与问题\n这是一段足够长的背景说明，解释任务为什么存在、已有方法的问题以及本文试图解决的具体痛点，确保章节有信息量。\n\n"
        "## 创新点\n本文围绕方法设计、训练流程和实验验证给出改进，并解释每个改进解决的问题和意义。\n\n"
        "## 一句话总结\n本文解决了一个具体研究问题并给出可验证的方法。\n\n"
        "## 方法主线\n"
        "### 机制流程\n"
        "方法先分析输入退化，再选择专家工具，最后聚合多个阶段的恢复结果，形成可解释的图像复原流程。\n"
        "### 关键公式\n"
        "核心公式用于描述阶段选择和工具调度之间的关系，并约束不同专家输出的融合方式。\n\n"
        "## 关键结果\n实验结果比较了多个基线、约束条件和退化场景，说明方法在主要指标上取得更稳定的表现。\n\n"
        "## 深度分析\n论文证据显示主要收益来自分阶段退化建模和专家工具调度，但证据仍集中在有限任务设置中。\n\n"
        "## 局限\n实验覆盖范围有限，部署复杂度和更多退化组合下的泛化仍需要进一步验证。\n\n"
        "## 总结\n这篇论文给出了一个围绕退化先验和专家调度的图像复原框架，结论边界主要受阶段划分和工具选择影响。"
    )

    assert "empty required section: 方法主线" not in result.errors


def test_knowledge_graph_extracts_research_nodes_and_edges():
    grounding_map = {
        "intro": [{"section_id": "1", "title": "Introduction", "text": "SWE-Agent studies tool-use for GitHub interaction."}],
        "method": [{"section_id": "2", "title": "Method", "text": "The method uses Transformer self-attention and GRPO training."}],
        "experiments": [{"section_id": "3", "title": "Experiments", "text": "Evaluation uses SWE-Bench benchmark and reports accuracy ablation."}],
        "claims": [],
    }

    graph = _build_knowledge_graph(grounding_map)
    node_types = {node["type"] for node in graph["nodes"]}
    edge_relations = {edge["relation"] for edge in graph["edges"]}

    assert {"concept", "method", "dataset", "evaluation"} <= node_types
    assert "describes_method" in edge_relations
    assert "uses_dataset" in edge_relations
    assert "reports_evaluation" in edge_relations


def test_required_report_sections_do_not_fabricate_sparse_draft_content():
    sparse = """# 论文精读笔记

### 1. 方法
模型先对输入进行分解，再通过专家模块和训练流程完成预测，实验部分围绕多个任务设置比较了主要指标。

### 2. 结论
结果表明该方法在论文设定的任务上具有稳定收益，但仍需要结合更多数据和部署条件判断泛化范围。
"""

    result = _ensure_required_report_sections(
        sparse,
        "The paper studies a model that decomposes inputs, uses expert modules, and evaluates the method on multiple task settings.",
        "A Test Paper About Expert Modules",
    )
    guard = _format_guard(result)

    assert "## 核心信息" in result
    assert "## 方法主线" in result
    assert "报告生成时只保留" not in result
    assert any("missing required section" in error for error in guard.errors)


def test_english_heavy_and_generic_sections_are_flagged_before_docx():
    english_abstract = (
        "This paper presents a model that decomposes visual inputs into multiple stages, "
        "uses expert modules for reasoning, and evaluates the approach on several task settings. "
        "The experiments compare the method with baseline systems and discuss limitations in deployment. "
        "The paper also studies ablation settings, robustness behavior, and metric changes across datasets."
    )
    summary = _ensure_required_report_sections(
        f"# Test\n\n## 摘要\n{english_abstract}",
        english_abstract,
        "A Test Paper About Expert Modules",
    )

    issues = _report_substance_issues(
        summary
        + "\n\n## 方法主线\n当前章节采用保守中文概括，后续可结合原文继续细化。"
    )

    joined = "；".join(issues)
    assert "疑似英文原文未整理" in joined
    assert "疑似模板兜底" in joined


def test_knowledge_graph_links_claims_to_source_sections():
    grounding_map = {
        "intro": [],
        "method": [{"section_id": "2", "title": "Method", "text": "retrieval OCR image enhancement actions during training"}],
        "experiments": [],
        "claims": [],
    }
    summary = """## 方法主线
模型使用 retrieval、OCR 和 image enhancement actions 完成训练。
"""

    graph = _build_knowledge_graph(grounding_map, summary)

    assert any(node["type"] == "claim" for node in graph["nodes"])
    assert any(edge["relation"] == "grounded_in" and edge["source_section"] == "2" for edge in graph["edges"])


def test_verifier_json_parser_is_conservative():
    passed = _parse_verification_result('{"pass": true, "errors": []}')
    failed = _parse_verification_result('```json\n{"pass": false, "errors": ["新增了原文没有的贡献"]}\n```')
    structured = _parse_verification_result(
        """{
            "passed": false,
            "hard_failures": [
                {
                    "type": "unsupported_core_claim",
                    "claim": "论文提出了新的数据集 XXX",
                    "reason": "grounding map 中没有数据集 XXX"
                }
            ],
            "soft_warnings": [
                {
                    "type": "weak_evidence",
                    "claim": "方法有较强泛化能力",
                    "reason": "原文只有单数据集实验"
                }
            ],
            "patch_suggestions": [
                {
                    "operation": "delete_claim",
                    "target": "论文提出了新的数据集 XXX"
                }
            ]
        }"""
    )
    invalid = _parse_verification_result("not json")

    assert passed.passed
    assert not failed.passed
    assert failed.errors == ["新增了原文没有的贡献"]
    assert failed.hard_failures[0]["type"] == "legacy_error"
    assert structured.hard_failures[0]["type"] == "unsupported_core_claim"
    assert structured.soft_warnings[0]["type"] == "weak_evidence"
    assert structured.patch_suggestions[0]["operation"] == "delete_claim"
    assert not invalid.passed
    assert invalid.errors


def test_verifier_soft_warnings_do_not_block_report():
    warning_only = _parse_verification_result(
        """{
            "passed": true,
            "hard_failures": [],
            "soft_warnings": [
                {
                    "type": "weak_evidence",
                    "claim": "方法有较强泛化能力",
                    "reason": "原文只有单数据集实验"
                }
            ],
            "patch_suggestions": []
        }"""
    )

    assert warning_only.passed
    assert warning_only.soft_warnings
    assert not _verification_should_block_report(warning_only)


def test_docx_document_xml_omits_verifier_warnings_appendix():
    xml = _document_xml(
        "paper.pdf",
        "# 测试论文\n## 方法主线\n方法描述。",
        [],
        [],
    )

    assert "Verifier Warnings" not in xml
    assert "weak_evidence" not in xml


def test_docx_quality_gate_blocks_incomplete_report():
    incomplete = "## 总结\n这篇论文讨论了图像恢复中的两个问题。"

    try:
        _assert_report_ready_for_docx(incomplete)
    except RuntimeError as exc:
        assert "总结完整性自检未通过" in str(exc)
        assert "缺少必要章节" in str(exc)
        return
    raise AssertionError("incomplete report was not blocked")


def test_verifier_format_error_does_not_block_report():
    invalid_json = VerificationResult(False, ["Verifier Agent 输出不是合法 JSON：missing JSON object"])
    unsupported_claim = VerificationResult(
        False,
        ["新增了原文没有的贡献"],
        hard_failures=[{"type": "unsupported_core_claim", "claim": "claim", "reason": "新增了原文没有的贡献"}],
    )
    mixed_guard_error = VerificationResult(
        False,
        ["Verifier Agent 输出不是合法 JSON：missing JSON object", "Asset Guard: asset id 9 is not in asset manifest"],
        hard_failures=[{"type": "guard_failure", "claim": "", "reason": "Asset Guard: asset id 9 is not in asset manifest"}],
    )

    assert not _verification_should_block_report(invalid_json)
    assert _verification_should_block_report(unsupported_claim)
    assert _verification_should_block_report(mixed_guard_error)


def test_verifier_format_error_is_recorded_as_soft_warning():
    invalid_json = VerificationResult(False, ["Verifier Agent 输出不是合法 JSON：missing JSON object"])

    result = _verification_format_warning(invalid_json)

    assert result.passed
    assert not result.errors
    assert result.soft_warnings[0]["type"] == "verifier_format_warning"
    assert "missing JSON object" in result.soft_warnings[0]["reason"]


def test_verifier_patch_suggestions_apply_one_revision_pass():
    summary = """## 方法主线
论文提出了新的数据集 XXX。
方法使用已有数据集验证。"""
    revised = _apply_verifier_patch_suggestions(
        summary,
        [{"operation": "delete_claim", "target": "论文提出了新的数据集 XXX。"}],
    )

    assert "新的数据集 XXX" not in revised
    assert "已有数据集" in revised


def test_two_column_prose_after_table_is_not_table_row():
    group = [
        line("DocVQA [24] (document question answering),", 60, 210, 260, 222),
        line("ChartQA, demonstrating strong effectiveness on", 320, 210, 550, 222),
    ]
    text = " ".join(item.text for item in group)

    assert not _row_looks_table_like(text, group)
    assert _row_is_prose_after_table(text, group, selected=True)


def test_numeric_multi_cell_row_still_looks_like_table():
    group = [
        line("Qwen3-VL", 60, 150, 120, 162),
        line("72.18", 150, 150, 180, 162),
        line("78.28", 210, 150, 240, 162),
        line("65.75", 280, 150, 310, 162),
    ]
    text = " ".join(item.text for item in group)

    assert _row_looks_table_like(text, group)
    assert not _row_is_prose_after_table(text, group, selected=True)


def test_table_section_label_stays_inside_table():
    group = [line("Closed-source commercial models", 66, 262, 155, 268)]
    text = " ".join(item.text for item in group)

    assert _row_looks_table_section_label(text, group)
    assert not _row_is_prose_after_table(text, group, selected=True)


def test_running_text_reference_is_not_table_caption():
    assert _caption_is_table("Table 1. Comparison of methods")
    assert _caption_is_table("Tab. 2: Video-MME results")
    assert _caption_is_table("Table 2 | Performance on multimodal benchmarks")
    assert not _caption_is_table("Tab. 1 presents a comprehensive comparison")


def test_running_text_reference_is_not_figure_caption():
    assert _caption_is_figure("Figure 3. Training stability analysis")
    assert _caption_is_figure("Fig. 2: Overview")
    assert _caption_is_figure("Fig 4. Ablation results")
    assert _caption_is_figure("Figure 4 | Fatal-aware masking")
    assert not _caption_is_figure("Figure 3 showing the per-seed test mAP distribution.")


def test_abstract_text_removes_footnote_and_joins_hyphenation():
    text = """Abstract
The model addresses text-to-linear-image generation: synthe-
*Work done during internship at Adobe.
sizing a high-quality scene-referred linear image for post-
processing. It represents the result as exposure brackets and uses
flow matching to generate aligned brackets for downstream editing.

1. Introduction
Display-referred images are limited.
"""

    abstract = _extract_abstract_from_text(text)

    assert "internship" not in abstract
    assert "synthesizing" in abstract
    assert "postprocessing" in abstract
    assert "Introduction" not in abstract


def test_core_info_title_uses_original_paper_title():
    summary = """# 中文标题

## 核心信息
- 标题: text-to-linear-image generation
- 中文标题: 线性图像生成
- 机构: Adobe

## 摘要
测试。
"""

    result = _enforce_core_original_title(
        summary,
        "Linear Image Generation by Synthesizing Exposure Brackets",
    )

    assert "- 原文标题: Linear Image Generation by Synthesizing Exposure Brackets" in result
    assert "text-to-linear-image generation" not in result


def test_supplied_paper_url_is_added_to_core_info_without_pdf_metadata():
    summary = """# 测试论文

## 核心信息
- 原文标题: Test Paper

## 摘要
测试。
"""
    url = "https://example.test/translation/test-paper.pdf"

    result = _enrich_core_info_from_pdf(summary, None, url)

    assert f"- 论文链接: {url}" in result


def test_multiline_title_keeps_collaboration_line(tmp_path):
    pdf_path = tmp_path / "multiline-title.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    first_line = "Visual Document Understanding and Reasoning: A Multi-Agent Collaboration"
    second_line = "Framework with Agent-Wise Adaptive Test-Time Scaling"
    page.insert_text((55, 105), first_line, fontsize=14.0)
    page.insert_text((125, 125), second_line, fontsize=14.4)
    page.insert_text((180, 165), "Xinlei Yu1  Chengming Xu2", fontsize=12.0)
    page.insert_text((180, 195), "National University of Singapore", fontsize=9.0)
    doc.save(pdf_path)
    doc.close()

    title = _extract_title_from_pdf(pdf_path)

    assert title == f"{first_line} {second_line}"
    assert not _looks_like_author_or_affiliation(first_line)


def test_core_info_original_title_deduplicates_legacy_title_fields():
    summary = """# 中文标题

## 核心信息
- 标题: Old English Title
- 论文题目: Old English Title
- 中文标题: 旧中文标题
- 作者: Test Author

## 摘要
正文。
"""

    result = _enforce_core_original_title(summary, "Correct Original English Title")

    assert result.count("Correct Original English Title") == 1
    assert "- 原文标题: Correct Original English Title" in result
    assert "- 标题:" not in result
    assert "- 论文题目:" not in result
    assert "- 中文标题: 旧中文标题" in result


def test_english_report_title_gets_chinese_fallback_title():
    summary = """# Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution

## 核心信息
- 标题: Self-Evolving Agentic Image Restoration via Deliberate Planning and Intuitive Execution
- 研究任务: 真实世界图像恢复，即从复杂退化观测图像中恢复高质量图像
- 方法名称: SEAR
- 核心思想: 慢速规划与快速记忆执行协同完成工具序列选择

## 摘要
正文。
"""

    result = _ensure_chinese_report_title(summary)

    assert result.startswith("# SEAR：面向真实世界图像恢复的慢速规划与快速记忆执行框架")
    assert "- 中文标题: SEAR：面向真实世界图像恢复的慢速规划与快速记忆执行框架" in result


def test_truncated_core_chinese_title_reuses_valid_report_title():
    summary = """# RobustVisRAG：视觉退化条件下具备因果感知能力的视觉检索增强生成

## 核心信息
- 原文标题: RobustVisRAG: Causality-Aware Vision-Based Retrieval-Augmented Generation under Visual Degradations
- 中文标题: RobustVisRAG：面向提升 Vision-based Retrieval-Au的论文精读
- 研究任务: 提升视觉检索增强生成在视觉退化条件下的鲁棒性

## 摘要
正文。
"""

    result = _ensure_chinese_report_title(summary)

    assert result.startswith("# RobustVisRAG：视觉退化条件下具备因果感知能力的视觉检索增强生成")
    assert "- 中文标题: RobustVisRAG：视觉退化条件下具备因果感知能力的视觉检索增强生成" in result
    assert "Retrieval-Au的论文精读" not in result


def test_background_sections_normalize_to_background_and_problem():
    summary = """# Title

## 研究背景
本文讨论长文档理解为什么困难。

## 研究问题
已有方法难以定位证据。
"""

    result = _normalize_final_sections(summary)

    assert result.count("## 背景与问题") == 1
    assert "## 背景与问题" in result
    assert "## 研究背景" not in result
    assert "## 研究问题" not in result


def test_docx_heading_backgrounds_are_distinct_and_text_only():
    heading1_xml = _paragraph("摘要", "Heading1")
    heading2_xml = _paragraph("方法主线", "Heading2")
    heading3_xml = _paragraph("机制流程", "Heading3")
    styles_xml = _styles_xml()
    heading1_properties = heading1_xml.split("</w:pPr>", 1)[0]
    heading2_properties = heading2_xml.split("</w:pPr>", 1)[0]
    heading3_properties = heading3_xml.split("</w:pPr>", 1)[0]
    heading1_run_properties = heading1_xml.split("<w:rPr>", 1)[1].split("</w:rPr>", 1)[0]
    heading2_run_properties = heading2_xml.split("<w:rPr>", 1)[1].split("</w:rPr>", 1)[0]
    heading3_run_properties = heading3_xml.split("<w:rPr>", 1)[1].split("</w:rPr>", 1)[0]

    assert "<w:shd" not in heading1_properties
    assert "<w:shd" not in heading2_properties
    assert "<w:shd" not in heading3_properties
    assert '<w:pBdr><w:left w:val="single"' in heading1_properties
    assert 'w:color="0F766E"' in heading1_properties
    assert 'w:fill="DCEFEA"' in heading1_run_properties
    assert 'w:fill="E7EDF8"' in heading2_run_properties
    assert 'w:fill="F4EAD5"' in heading3_run_properties
    assert '<w:color w:val="0F766E"/>' in heading3_run_properties
    assert "2563EB" not in styles_xml
    assert "1D4ED8" not in styles_xml


def test_docx_markdown_heading_levels_map_to_distinct_styles():
    summary = """# 测试报告

## 一级标题
一级正文。

### 二级标题
二级正文。

#### 三级标题
三级正文。
"""

    xml = _document_xml("paper.pdf", summary, [], [])

    assert '<w:pStyle w:val="Heading1"' in xml
    assert '<w:pStyle w:val="Heading2"' in xml
    assert '<w:pStyle w:val="Heading3"' in xml


def test_metadata_uses_legacy_light_teal_fill():
    xml = _paragraph("- 标题: Test", "Metadata")
    paragraph_properties = xml.split("</w:pPr>", 1)[0]

    assert '<w:shd w:val="clear" w:color="auto" w:fill="F2F8F7"/>' in paragraph_properties


def test_latex_text_is_rendered_as_readable_inline_text():
    text = _normalize_inline_text(r"$max(H_I, W_I) \times s \geq 4000$ and $\{2, 4, 8, 16\}$ geq eta")

    assert "\\" not in text
    assert "$" not in text
    assert "≥" in text
    assert "geq" not in text
    assert "η" in text
    assert "×" in text


def test_latex_set_notation_is_rendered_without_escape_garbage():
    text = _normalize_inline_text(r"从候选集 $\{2, 4, 8, 16\}$ 中选择 $s$，使 $Q_I \geq \eta$。")

    assert "$" not in text
    assert "\\" not in text
    assert "geq" not in text
    assert "{2, 4, 8, 16}" not in text
    assert "2, 4, 8, 16" in text
    assert "Q_I ≥ η" in text


def test_section_lists_reflow_to_plain_paragraphs_not_note_cards():
    lines = _reflow_markdown_lines(
        """# Title

## 创新点
- 第一点说明。
- 第二点说明。
"""
    )

    assert not any("[NOTE_CARD]" in line for line in lines)
    assert any("第一点说明。第二点说明。" in line for line in lines)


def test_document_xml_does_not_append_unused_assets_to_tail_section():
    summary = """# Title

## 摘要
这里解释正文。

[[ASSET:1]]
"""
    assets = [
        PaperAsset("figure", 1, Path("used.png"), "Fig. 1 overview"),
        PaperAsset("formula", 2, Path("unused.png"), "关键公式：x = y (271)"),
    ]

    xml = _document_xml(
        "paper.pdf",
        summary,
        assets,
        [(assets[0].path, "image1.png", "rId4"), (assets[1].path, "image2.png", "rId5")],
    )

    assert "关键图表" not in xml
    assert "rId4" in xml
    assert "rId5" not in xml


def test_formula_asset_label_ignores_unreasonable_ocr_numbers():
    asset = PaperAsset("formula", 2, Path("formula.png"), "关键公式：x = y (271)")

    assert _original_asset_label(asset) == ""


def test_partial_stream_content_only_allowed_for_chunk_notes():
    enough_content = "这是已经生成的中文分段笔记。" * 30
    chunk_request = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "请阅读论文第 5/14 段内容，生成分段笔记。"},
        ]
    }
    final_request = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "请整合为完整报告。"},
        ]
    }

    assert _stream_request_allows_partial_content(chunk_request, enough_content)
    assert not _stream_request_allows_partial_content(final_request, enough_content)
    assert not _stream_request_allows_partial_content(chunk_request, "太短")


def test_codex_config_disables_proxy_by_default():
    config = _resolve_codex_config(
        {
            "CODEX_BASE_URL": "https://api.example.test/v1",
            "CODEX_API_KEY": "test-key",
            "CODEX_MODEL": "test-model",
        }
    )
    proxied_config = _resolve_codex_config(
        {
            "CODEX_BASE_URL": "https://api.example.test/v1",
            "CODEX_API_KEY": "test-key",
            "CODEX_MODEL": "test-model",
            "CODEX_USE_PROXY": "true",
        }
    )

    assert not config.use_proxy
    assert proxied_config.use_proxy


def test_unlabeled_table_asset_does_not_get_fake_table_number():
    asset = PaperAsset("table", 11, Path("chart.png"), "Table on page 11", "legend text")
    label = _asset_display_label(2, asset, {"figure": 0, "table": 1, "formula": 0}, {})

    assert label == "第 11 页表格截图"
    assert "表 2" not in label


def test_table_rect_expands_to_zero_height_bottom_border():
    class FakePage:
        rect = fitz.Rect(0, 0, 600, 800)

        def get_drawings(self):
            return [{"rect": fitz.Rect(100, 198.5, 300, 198.5)}]

    rect = fitz.Rect(110, 120, 290, 195)
    expanded = _expand_table_rect_to_borders(FakePage(), rect)

    assert expanded.y1 > rect.y1


def test_captioned_figure_crop_does_not_cross_previous_table():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            return {"blocks": []}

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(58, 120, 520, 390)},
                {"rect": fitz.Rect(86, 432, 282, 626)},
                {"rect": fitz.Rect(320, 432, 522, 626)},
            ]

    lines = [
        line("RefCOCO", 75, 158, 140, 171),
        line("Ref-L4", 190, 158, 250, 171),
        line("Lisa", 335, 158, 380, 171),
        line("90.62 (+0.17)", 64, 210, 150, 224),
        line("74.54 (+1.28)", 190, 210, 280, 224),
        line("65.86 (+1.99)", 330, 210, 420, 224),
        line("59.44 (+2.94)", 430, 376, 520, 390),
        line("Figure 3. Performance curves of different post-training paradigms", 50, 690, 555, 704),
    ]

    rect = _visual_rect_for_caption(FakePage(), lines[-1].rect, lines)

    assert rect is not None
    assert rect.y0 > 400
    assert rect.y1 < 680


def test_captioned_figure_crop_does_not_absorb_left_column_body():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            return {"blocks": []}

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(48, 180, 285, 440)},
                {"rect": fitz.Rect(405, 175, 548, 260)},
                {"rect": fitz.Rect(393, 278, 548, 392)},
            ]

    lines = [
        line("Over the past decades, researchers have abstracted", 48, 188, 284, 202),
        line("various degradation phenomena into independent IR tasks,", 48, 206, 284, 220),
        line("Figure 1: The five stages of human process of IR", 393, 416, 552, 430),
    ]

    rect = _visual_rect_for_caption(FakePage(), lines[-1].rect, lines)

    assert rect is not None
    assert rect.x0 > 360
    assert rect.x1 < 570


def test_roman_table_number_is_detected_normalized_and_guarded():
    asset = PaperAsset(
        "table",
        6,
        Path("table-i.png"),
        "TABLE I PERFORMANCE COMPARISON ACROSS CPU, GPU, AND FPGA.",
        text="Metric CPU GPU FPGA\nLatency 40.2 6.1 3.5",
    )

    assert _caption_is_table("TABLE I")
    assert _original_asset_label(asset) == "表 1"
    assert _visual_caption_identity(asset)
    assert ("table", "1") in _critical_referenced_asset_keys_in_text("Table I reports latency.")


def test_key_results_table_reference_cannot_pass_without_table_asset():
    result = _asset_guard(
        "## 关键结果\nTable I reports the main latency and throughput comparison.",
        [],
    )

    assert result.status == "failed"
    assert any("没有可嵌入的表格截图" in error for error in result.errors)


def test_missing_formula_assets_get_explicit_source_evidence_disclosure():
    summary = (
        "## 方法主线\n"
        "### 关键公式\n"
        "Q-learning 调度依据状态、动作和奖励更新策略。\n\n"
        "## 关键结果\n结果稳定。"
    )

    result = _ensure_formula_evidence_disclosure(summary, [], [])

    assert "原文没有给出可独立截取的编号公式或显示方程" in result
    assert "不把通用 Q-learning 等式补写成论文原始公式" in result


def test_formula_evidence_removes_stale_absence_disclosure():
    summary = _ensure_formula_evidence_disclosure("### 关键公式\n公式（1）解释图像特征。", [], [])
    assets = [PaperAsset("formula", 1, Path("formula.png"), "公式 1 截图", text="x = y (1)")]
    compiled = _compile_report_asset_references(summary, assets)

    assert "原文没有给出" not in compiled
    assert "Q-learning" not in compiled
    assert "图像特征" in compiled
    assert "[[ASSET:1]]" in compiled
    assert _asset_guard(compiled, assets).status == "passed"
    assert _compile_report_asset_references(compiled, assets) == compiled


def test_formula_candidates_without_screenshot_fail_asset_guard():
    result = _asset_guard(
        "## 方法主线\n### 关键公式\n公式1定义训练目标。",
        [],
        ["L = x + y (1)"],
    )

    assert result.status == "failed"
    assert any("论文存在公式候选" in error for error in result.errors)


def test_code_expressions_do_not_become_mandatory_formula_screenshots():
    text = """
    for(int i = 0; i < P_SIZE; i++)
    #pragma HLS LOOP_TRIPCOUNT min=P_SIZE max=P_SIZE
    result[i*P_SIZE+j] = A[i*P_SIZE+j] + B[i];
    """

    assert _extract_formula_candidates(text) == []


def test_core_info_is_enriched_from_pdf_front_matter(tmp_path):
    pdf_path = tmp_path / "2601.12345.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((80, 130), "Alice Smith")
    page.insert_text((80, 150), "Example University")
    page.insert_text((80, 170), "alice@example.edu")
    page.insert_text((20, 240), "arXiv:2601.12345v1 [cs.AI] 27 Jan 2026")
    document.save(pdf_path)
    document.close()
    summary = "## 核心信息\n- 原文标题: Test Paper\n- 中文标题: 测试论文\n\n## 摘要\n正文"

    result = _enrich_core_info_from_pdf(summary, pdf_path)

    assert "- 作者: Alice Smith" in result
    assert "- 机构: Example University" in result
    assert "- 领域: arXiv cs.AI" in result
    assert "https://arxiv.org/abs/2601.12345" in result


def test_front_matter_metadata_keeps_institution_names_and_excludes_arxiv_from_authors(tmp_path):
    pdf_path = tmp_path / "2601.19263.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((210, 125), "Talha Coskun")
    page.insert_text((210, 145), "University of Illinois Urbana-Champaign")
    page.insert_text((416, 125), "Hiruna Vishwamith")
    page.insert_text((416, 145), "University of Moratuwa")
    page.insert_text((20, 225), "arXiv:2601.19263v1 [cs.AR] 27 Jan 2026")
    document.save(pdf_path)
    document.close()

    metadata = _extract_front_matter_metadata(pdf_path)

    assert metadata["作者"] == "Talha Coskun、Hiruna Vishwamith"
    assert metadata["机构"] == "University of Illinois Urbana-Champaign；University of Moratuwa"
    assert "arXiv" not in metadata["作者"]


def test_front_matter_metadata_stops_author_scan_at_abstract(tmp_path):
    pdf_path = tmp_path / "2605.15226.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((215, 180), "Qingyun Zou1")
    page.insert_text((300, 180), "Feng Yu1")
    page.insert_text((215, 195), "Jiahao Cui1")
    page.insert_text((238, 210), "1National University of Singapore")
    page.insert_text((284, 245), "Abstract")
    page.insert_text((143, 268), "We ask whether agentic AI systems built for software engineering transfer to")
    page.insert_text((20, 225), "arXiv:2605.15226v1 [cs.AR] 13 May 2026")
    document.save(pdf_path)
    document.close()

    metadata = _extract_front_matter_metadata(pdf_path)

    assert "Qingyun Zou1" in metadata["作者"]
    assert "Feng Yu1" in metadata["作者"]
    assert "Jiahao Cui1" in metadata["作者"]
    assert "We ask whether" not in metadata["作者"]
    assert metadata["机构"] == "National University of Singapore"


def test_front_matter_metadata_handles_inline_abstract_and_long_author_list(tmp_path):
    pdf_path = tmp_path / "metadata.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((100, 130), "MV2GF: Multi-view Pedestrian Detection")
    page.insert_text((100, 145), "with a Visual Geometric Foundation Model")
    page.insert_text((100, 180), "Taiga Yamane, Satoshi Suzuki, Ryo Masumura, Shota Orihashi,")
    page.insert_text((100, 195), "Tomohiro Tanaka, Mana Ihori, and Naoki Makishima")
    page.insert_text((100, 215), "Human Informatics Laboratories, NTT, Inc., Japan")
    page.insert_text((100, 255), "Abstract. Multi-View Pedestrian Detection aims to detect")
    page.insert_text((100, 268), "MV2GF fuses task-specific features with general-purpose features")
    document.save(pdf_path)
    document.close()

    metadata = _extract_front_matter_metadata(pdf_path)

    assert metadata["作者"] == "、".join([
        "Taiga Yamane", "Satoshi Suzuki", "Ryo Masumura", "Shota Orihashi",
        "Tomohiro Tanaka", "Mana Ihori", "Naoki Makishima",
    ])
    assert metadata["机构"] == "Human Informatics Laboratories, NTT, Inc., Japan"


def test_core_info_enrichment_replaces_model_metadata_with_pdf_metadata(tmp_path):
    pdf_path = tmp_path / "metadata.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((215, 180), "Alice Smith1")
    page.insert_text((238, 195), "1Example University")
    page.insert_text((284, 245), "Abstract")
    page.insert_text((20, 225), "arXiv:2605.15226v1 [cs.AR] 13 May 2026")
    document.save(pdf_path)
    document.close()

    result = _enrich_core_info_from_pdf(
        "## 核心信息\n- 作者: Wrong Author\n- 机构: Wrong Institute\n\n## 摘要\n正文",
        pdf_path,
    )

    assert "- 作者: Alice Smith1" in result
    assert "Wrong Author" not in result
    assert "- 机构: Example University" in result


def test_front_matter_keeps_embedded_authors_for_wrapped_title_and_names(tmp_path):
    pdf_path = tmp_path / "wrapped.pdf"
    names = ["Alice Smith", "Bob Jones", "Chen Wang", "Dana Brown"]
    with fitz.open() as document:
        page = document.new_page(width=612, height=792)
        page.insert_text((100, 130), "Wide Field Imaging with\nComputational Mirrors", fontsize=14)
        page.insert_text((100, 180), "Alice Smith1, Bob Jones1, Chen Wang1, and Dana\nBrown2")
        page.insert_text((100, 220), "1 Example University")
        page.insert_text((100, 250), "Abstract. Optical imaging")
        document.set_metadata({"author": "; ".join(names)})
        document.save(pdf_path)

    metadata = _extract_front_matter_metadata(pdf_path)
    assert metadata["作者"] == "、".join(names)
    assert metadata["机构"] == "Example University"


def test_substance_guard_requires_evidence_rich_background_paragraphs():
    issues = _report_substance_issues(
        "## 背景与问题\n只有一段很短的背景。\n\n"
        "## 摘要\n这是摘要。\n\n## 方法主线\n这是方法。\n\n"
        "## 关键结果\n这是结果。\n\n## 深度分析\n这是分析。\n\n## 总结\n这是总结。"
    )

    assert any("背景与问题信息量不足" in issue for issue in issues)


def test_substance_repair_targets_only_the_sections_named_by_findings():
    summary = _valid_test_summary()

    targets = _substance_issue_sections(
        summary,
        ["背景与问题信息量不足：至少需要两个证据化自然段"],
    )

    assert targets == ("背景与问题",)
    assert "摘要" not in targets


def test_replacing_one_report_section_preserves_healthy_neighbors():
    summary = "## 摘要\n健康摘要。\n\n## 背景与问题\n旧背景。\n\n## 创新点\n健康创新点。"

    result = _replace_report_section_body(
        summary,
        "背景与问题",
        "新背景第一段。\n\n新背景第二段。",
    )

    assert _section_body(result, "摘要").strip() == "健康摘要。"
    assert "新背景第一段" in _section_body(result, "背景与问题")
    assert _section_body(result, "创新点").strip() == "健康创新点。"


def test_section_and_full_report_repairs_are_transactional():
    incumbent = _valid_test_summary()
    damaged_body = "新背景。\n\n## 总结\n错误地覆盖相邻章节。"
    damaged = _replace_report_section_body(incumbent, "背景与问题", damaged_body)

    assert not _report_section_repair_is_safe(incumbent, damaged, "背景与问题", damaged_body)
    assert not _report_rewrite_is_safe(incumbent, "## 方法主线\n只剩一个局部章节。")
    assert _report_rewrite_is_safe(incumbent, incumbent.replace("测试报告模拟", "论文报告提出", 1))


def test_right_column_caption_same_row_does_not_absorb_left_column_prose():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("FPGAs via automated Verilog generation", 49, 350.6, 300, 361.0),
        line("Fig. 1. Overview of the scheduling agent.", 312, 350.6, 563, 361.0),
        line("The agent observes state and reward signals.", 312, 363, 555, 374),
    ]

    caption, rect = _caption_text_and_rect(lines, 1, FakePage(), "figure")

    assert caption.startswith("Fig. 1")
    assert "Verilog generation" not in caption
    assert rect.x0 >= 312


def test_right_column_caption_crossing_page_midpoint_does_not_absorb_left_figure():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Figure 4: Repository-application composition", 108, 76, 236, 118),
        line("Table 2: Benchmark statistics: SWE-bench Verified", 250, 76, 504, 108),
        line("SWE-bench Phoenix-bench Mean Max", 387, 111, 495, 126),
    ]

    caption, rect = _caption_text_and_rect(lines, 1, FakePage(), "table")

    assert caption.startswith("Table 2")
    assert "Figure 4" not in caption
    assert rect.x0 >= 250


def test_fragmented_left_caption_does_not_pollute_adjacent_right_table_caption():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Figure", 108, 76.1, 134.5, 86.2),
        line("4:", 150.5, 76.1, 158.4, 86.2),
        line("Repository-", 188.4, 76.1, 236.4, 86.2),
        line("Table 2: Benchmark statistics: SWE-bench Verified", 250.3, 76.2, 504, 86.1),
        line("application", 108, 87, 153.2, 97.1),
        line("composition", 184.5, 87, 234.7, 97.1),
        line("instances versus the current Phoenix-bench runner", 250.6, 87.2, 504.2, 97),
        line("across the repositories", 108, 98, 236.4, 108),
        line("corpus with 511 Verilog instances.", 250.6, 98, 436, 108),
    ]

    caption, rect = _caption_text_and_rect(lines, 3, FakePage(), "table")

    assert caption.startswith("Table 2")
    assert "Figure" not in caption
    assert "Repository" not in caption
    assert "application composition" not in caption
    assert rect.x0 >= 250


def test_fragmented_table_caption_is_recovered_without_matching_body_reference():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Complexity analysis.", 134.7, 511.68, 244.7, 521.65),
        line("Table", 256.8, 511.69, 280.9, 521.65),
        line("2", 289.6, 511.69, 294.6, 521.65),
        line("re-", 303.3, 511.69, 315.0, 521.65),
        line("Table", 324.9, 513.13, 350.3, 522.10),
        line("2:", 359.3, 513.13, 367.6, 522.10),
        line("Complexity", 376.6, 511.73, 422.9, 523.02),
    ]

    recovered = _merge_fragmented_table_caption_lines(lines, FakePage())
    captions = [item for item in recovered if _caption_is_table(item.text)]

    assert len(captions) == 1
    assert captions[0].text == "Table 2:"
    assert captions[0].rect.x0 >= 324


def test_subfigure_headings_below_caption_start_a_new_visual_object():
    assert _caption_row_starts_adjacent_visual(
        [
            line("(a) Failed Cases by Issue Category", 114, 218, 165, 222),
            line("(b) Failure Reason by Issue Category", 223, 218, 278, 222),
        ]
    )
    assert not _caption_row_starts_adjacent_visual(
        [line("(a) single continuation", 114, 218, 210, 222)]
    )


def test_figure_caption_stops_before_adjacent_subfigure_headings():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Figure 6: SWE-bench Verified vs Phoenix-bench", 302, 190, 504, 200),
        line("for four representative agent and backbone pairs;", 302, 201, 489, 211),
        line("(a) Failed Cases by Issue Category", 314, 218, 365, 222),
        line("(b) Failure Reason by Issue Category", 422, 218, 477, 222),
    ]

    caption, rect = _caption_text_and_rect(lines, 0, FakePage(), "figure")

    assert caption.endswith("pairs;")
    assert "Failed Cases" not in caption
    assert rect.y1 <= 211


def test_full_width_composite_table_caption_keeps_both_subtables():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Agent 194/511 (38.0%)", 108, 110, 330, 120),
        line("No Edit 73/94 77.7%", 362, 110, 488, 120),
    ]
    rect, text = _expand_composite_table_rect(
        FakePage(),
        "Table 5: (a) resolved rate. (b) rescue rate.",
        fitz.Rect(108, 70, 504, 92),
        fitz.Rect(108, 100, 334, 160),
        "Agent 194/511 (38.0%)",
        lines,
    )

    assert rect.x1 >= 488
    assert "No Edit" in text


def test_model_only_identity_findings_need_independent_local_support():
    measurements = VisualMeasurements(
        asset_id=1,
        kind="figure",
        width=1200,
        height=800,
        marker_present=True,
        caption_identity=True,
        bbox_valid=True,
        bbox_within_page=True,
        table_border_closed=None,
        numeric_values=0,
        body_rows=0,
        text_only=False,
        overlapping_objects=0,
        page_number=2,
    )

    assert not _visual_model_issue_has_independent_support("type_mismatch", measurements)
    assert _visual_model_issue_has_independent_support(
        "mixed_objects",
        measurements,
    )


def test_figure_caption_does_not_absorb_following_body_text():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Figure 5. The impact of hard data ratio on OOD performance.", 62, 530, 520, 545),
        line("To investigate why a small number of hard samples can", 70, 574, 520, 589),
    ]

    text, rect = _caption_text_and_rect(lines, 0, FakePage(), "figure")

    assert "To investigate" not in text
    assert rect.y1 < 560


def test_figure_caption_keeps_long_caption_until_final_sentence():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Figure 1. We illustrate the state-transition behavior of OVOD-", 317, 460, 553, 470),
        line("Agent as it iteratively updates its category hypothesis. Starting", 317, 471, 553, 481),
        line("from an initial dictionary lookup, the agent applies attribute-aware", 317, 482, 553, 492),
        line("actions that adjust color, texture, and spatial cues to produce a", 317, 493, 553, 503),
        line("more accurate and grounded state description. The number of re-", 317, 504, 553, 514),
        line("quired actions varies across images, from single-step updates to", 317, 515, 553, 525),
        line("multi-step reasoning.", 317, 526, 410, 536),
        line("The remainder of this section describes the training objective.", 317, 548, 553, 558),
    ]

    text, rect = _caption_text_and_rect(lines, 0, FakePage(), "figure")

    assert text.endswith("multi-step reasoning.")
    assert "remainder of this section" not in text
    assert rect.y1 == 536


def test_fallback_figure_crop_trims_body_text_above_plot():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    caption = line("Figure 5. The impact of hard data ratio on OOD performance.", 62, 530, 520, 545)
    lines = [
        line("We observe that standard SFT, which incorporates only", 48, 120, 520, 136),
        line("but emerges clearly even at low mixing ratios.", 48, 236, 472, 252),
        line("ImageNet-R", 143, 272, 225, 286),
        line("+5% hard data", 168, 330, 258, 344),
        caption,
    ]

    rect = _fallback_visual_rect_for_caption(FakePage(), caption.rect, lines)

    assert rect is not None
    assert rect.y0 > 255
    assert rect.y0 < 285


def test_fallback_figure_crop_does_not_extend_below_caption():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    caption = line("Fig. 5: Qualitative comparison on the real-world dataset.", 192, 314, 424, 326)
    lines = [
        line("Input", 180, 279, 200, 292),
        line("Noise+Blur", 169, 290, 211, 302),
        caption,
        line("Table 4: Ablation study on the Group B dataset.", 135, 337, 481, 348),
    ]

    rect = _fallback_visual_rect_for_caption(FakePage(), caption.rect, lines)

    assert rect is not None
    assert rect.y1 < caption.rect.y0


def test_fallback_figure_crop_keeps_wide_short_graphic_group():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            assert kind == "dict"
            return {
                "blocks": [
                    {"type": 1, "bbox": (246, 116, 291, 185)},
                    {"type": 1, "bbox": (293, 163, 338, 199)},
                    {"type": 1, "bbox": (340, 212, 385, 249)},
                    {"type": 1, "bbox": (387, 212, 432, 249)},
                    {"type": 1, "bbox": (435, 259, 479, 295)},
                    {"type": 1, "bbox": (135, 212, 245, 280)},
                ]
            }

        def get_drawings(self):
            return []

    caption = line("Fig. 5: Qualitative comparison on the real-world dataset.", 192, 314, 424, 326)
    lines = [
        line("Input", 180, 279, 200, 292),
        line("Noise+Blur", 169, 290, 211, 302),
        caption,
        line("Table 4: Ablation study on the Group B dataset.", 135, 337, 481, 348),
    ]

    rect = _fallback_visual_rect_for_caption(FakePage(), caption.rect, lines)

    assert rect is not None
    assert rect.y0 < 125
    assert rect.y1 < caption.rect.y0
    assert rect.width > 500


def test_captioned_figure_prefers_graphic_region_above_caption_over_body_below():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            assert kind == "dict"
            return {
                "blocks": [
                    {"type": 1, "bbox": (52, 57, 561, 305)},
                    {"type": 1, "bbox": (138, 132, 296, 303)},
                    {"type": 1, "bbox": (304, 144, 478, 303)},
                    {"type": 1, "bbox": (52, 328, 561, 388)},
                ]
            }

        def get_drawings(self):
            return []

    caption = line("Fig. 3: Overview of the SEAR Framework.", 135, 315, 481, 327)
    lines = [
        line("Fast Track", 200, 258, 225, 267),
        line("Deliberate Planner", 260, 276, 288, 293),
        caption,
        line("The method starts with problem formulation.", 135, 394, 481, 404),
    ]

    rect = _visual_rect_for_caption(FakePage(), caption.rect, lines)

    assert rect is not None
    assert rect.y0 < 70
    assert rect.y1 < caption.rect.y0


def test_captioned_figure_crop_includes_text_labels_tightly_above_graphic():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            assert kind == "dict"
            return {
                "blocks": [
                    {"type": 1, "bbox": (144, 119, 228, 163)},
                    {"type": 1, "bbox": (228, 119, 481, 163)},
                    {"type": 1, "bbox": (144, 148, 229, 192)},
                    {"type": 1, "bbox": (228, 148, 481, 192)},
                    {"type": 1, "bbox": (144, 174, 229, 218)},
                    {"type": 1, "bbox": (228, 174, 481, 218)},
                ]
            }

        def get_drawings(self):
            return []

    caption = line("Fig. 4: Qualitative comparison.", 135, 228, 481, 261)
    lines = [
        line("Input", 178, 115, 195, 124),
        line("DADAOD [16]", 246, 116, 296, 124),
        line("DA-F2F (Ours)", 330, 116, 379, 124),
        line("Ground-Truth", 416, 116, 460, 124),
        line("Foggy.", 135, 129, 143, 150),
        line("BDD. SIM.", 135, 162, 143, 211),
        caption,
    ]

    rect = _visual_rect_for_caption(FakePage(), caption.rect, lines)

    assert rect is not None
    assert rect.y0 <= 115
    assert rect.y0 > 105
    assert rect.y1 < caption.rect.y0


def test_figure_crop_ignores_vertical_arxiv_margin_but_keeps_top_label():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            return {"blocks": [{"type": 1, "bbox": (138, 262, 477, 353)}]}

        def get_drawings(self):
            return []

    caption = line("Fig. 1: Comparison.", 135, 359, 481, 368)
    lines = [
        line("arXiv:2512.23709v3 [cs.CV]", 24, 219, 44, 573),
        line("author@example.com", 185, 227, 430, 236),
        line("Comparison", 200, 258, 260, 266),
        caption,
    ]
    rect = _visual_rect_for_caption(FakePage(), caption.rect, lines)
    assert rect is not None
    assert rect.y0 == 258
    assert rect.y1 < caption.rect.y0


def test_captioned_figure_crop_trims_front_matter_above_first_page_figure():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, kind):
            assert kind == "dict"
            return {
                "blocks": [
                    {"type": 1, "bbox": (219, 184, 637, 419)},
                    {"type": 1, "bbox": (318, 232, 342, 250)},
                    {"type": 1, "bbox": (477, 232, 553, 307)},
                ]
            }

        def get_drawings(self):
            return []

    caption = line("Figure 1.", 317, 380, 351, 389)
    lines = [
        line("1Amazon, 2Northeastern University", 145, 176, 487, 190),
        line("jianglinlu@outlook.com, author@example.com", 103, 193, 526, 203),
        line("Input", 352, 237, 366, 243),
        caption,
    ]

    rect = _visual_rect_for_caption(FakePage(), caption.rect, lines)

    assert rect is not None
    assert rect.y0 > 205
    assert rect.y1 < caption.rect.y0


def test_figure_labels_are_not_misclassified_as_front_matter():
    assert not _line_is_front_matter_or_body_before_figure("Retrieval (MRR@10)")
    assert not _line_is_front_matter_or_body_before_figure(
        "Patch Token x_i + Non-causal Token z_nc"
    )
    assert _line_is_front_matter_or_body_before_figure("author.name@example.com")


def test_local_visual_asset_guard_blocks_caption_only_figure():
    with TemporaryDirectory() as tmp:
        image_path = Path(tmp) / "caption-only.png"
        Image.new("RGB", (900, 150), "white").save(image_path)
        asset = PaperAsset("figure", 1, image_path, "Fig. 3: Overview")

        issues = _local_visual_asset_issues(1, asset)

    assert any(issue["severity"] == "error" and "text-only" in issue["message"] for issue in issues)


def test_sparse_pdf_plot_is_not_misclassified_as_text_only():
    with TemporaryDirectory() as tmp:
        temp_path = Path(tmp)
        image_path = temp_path / "sparse-plot.png"
        Image.new("RGB", (720, 630), "white").save(image_path)

        pdf_path = temp_path / "paper.pdf"
        doc = fitz.open()
        page = doc.new_page(width=612, height=792)
        plot_rect = fitz.Rect(318, 165, 554, 343)
        page.draw_rect(plot_rect, width=1)
        page.draw_rect(fitz.Rect(345, 185, 530, 323), width=1)
        page.draw_polyline([(355, 220), (390, 245), (435, 258), (520, 270)], width=2)
        doc.save(pdf_path)
        doc.close()

        asset = PaperAsset(
            "figure",
            1,
            image_path,
            "Figure 2. Empirical reward variance.",
            rect=plot_rect,
        )
        measurements = _visual_asset_measurements(
            1,
            asset,
            "[[ASSET:1]]",
            [asset],
            pdf_path,
        )

    assert measurements.text_only is False


def test_guard_failure_preserves_typed_reason_without_legacy_duplicate():
    message = "asset 4 deterministic visual check failed: figure candidate is text-only"
    finding = Finding.create(
        stage="visual_guard",
        severity="error",
        confidence=0.9,
        asset_id=4,
        reason_code="visual_crop_invalid",
        human_message=message,
        provenance=("visual_guard:deterministic",),
    )
    guard = GuardResult(
        name="Visual Asset Guard",
        status="failed",
        errors=[message],
        findings=[finding],
    )
    verification = VerificationResult(False)

    _add_guard_failures_to_verification(
        verification,
        [f"Visual Asset Guard: {message}"],
        [guard],
    )

    assert [item.reason_code for item in verification.findings] == ["visual_crop_invalid"]
    assert verification.hard_failures[0]["type"] == "visual_crop_invalid"
    assert verification.hard_failures[0]["reason_code"] == "visual_crop_invalid"


def test_formula_clip_rect_excludes_same_row_prose_fragments():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    formula = line("rho = sqrt((x_pred - x_gt)^2 + (y_pred - y_gt)^2)", 225, 240, 454, 252)
    lines = [
        line("weights and", 72, 240, 118, 252),
        formula,
        line("(3)", 526, 240, 544, 252),
        line("As shown", 573, 240, 611, 252),
    ]

    rect = _formula_clip_rect(FakePage(), formula.rect, lines)

    assert rect.x0 > 190
    assert rect.x1 < 570
    assert rect.x0 <= formula.rect.x0
    assert rect.x1 >= 544


def test_formula_clip_rect_keeps_second_line_of_multiline_equation():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    first_line = line("Theta = 1/N sum Delta", 80, 556, 270, 574)
    lines = [
        first_line,
        line("(10)", 278, 580, 295, 592),
        line("= 1/N sum grad log p * M", 110, 601, 275, 620),
        line("This formulation is stable.", 58, 646, 294, 658),
    ]

    rect = _formula_clip_rect(FakePage(), first_line.rect, lines)

    assert rect.y0 <= 552
    assert rect.y1 >= 630
    assert rect.y1 < 646


def test_formula_clip_rect_merges_split_spans_across_page_gutter():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    anchor = line(r"= \sqrt {\frac {1}{HW}}", 380, 440, 460, 456)
    lines = [
        line(r"\mathbf {F}^{t}_{h,w,c}", 128, 438, 208, 454),
        line(r"\sum _{h=1}^{H}", 220, 439, 296, 455),
        line(r"= \sqrt {\frac {1}{HW}}", 380, 440, 460, 456),
        line("(2)", 468, 444, 481, 454),
        line("As shown in the following figure.", 132, 462, 310, 474),
    ]

    rect = _formula_clip_rect(FakePage(), anchor.rect, lines)

    assert rect.x0 < 130
    assert rect.x1 > 480
    assert rect.y1 < 490


def test_numbered_formula_clip_keeps_split_left_spans_and_number():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    number = line("(9)", 468, 316, 481, 326)
    lines = [
        line(r"\mathcal {L}_{tgt} = -", 205, 314, 302, 328),
        line(r"\frac {1}{HW} \sum W log", 305, 315, 415, 329),
        number,
        line("where the integration of W", 135, 338, 290, 350),
    ]

    rect, text = _numbered_formula_clip(FakePage(), number, lines)

    assert rect.x0 < 205
    assert rect.x1 > 480
    assert "(9)" in text
    assert "where" not in text.lower()


def test_numbered_formula_clip_stops_at_standalone_where_between_equations():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    number = line("(8)", 468, 395, 481, 406)
    lines = [
        line("H(M) = sum P log P", 240, 349, 420, 360),
        line("(7)", 468, 349, 481, 360),
        line("i=1", 290, 364, 310, 372),
        line("where", 135, 380, 161, 390),
        line("P(C_i) =", 264, 389, 334, 407),
        line("C_i / sum C_j", 345, 395, 420, 417),
        number,
        line("and C_i denotes the number of active locations.", 135, 423, 481, 434),
    ]
    rect, text = _numbered_formula_clip(FakePage(), number, lines)
    assert 372 < rect.y0 < 389
    assert rect.y1 < 423
    assert "i=1" not in text
    assert "(7)" not in text
    assert "(8)" in text
    assert "C_i / sum C_j" in text


def test_numbered_formula_clip_excludes_math_prose_and_its_detached_accent():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    number = line("(5)", 468, 651, 481, 662)
    formula = line(r"\mathcal {L}_{det} = \mathrm {FocalLoss}(M, \bar {M})", 205, 649, 420, 664)
    lines = [
        line("M in R and the ground truth offset map O, as", 135, 629, 445, 645),
        line("~", 139, 630, 144, 640),
        formula,
        number,
        line("where M is the image map and O = x + y.", 135, 676, 481, 687),
    ]

    rect, text = _numbered_formula_clip(FakePage(), number, lines)

    assert rect.y0 > 645
    assert rect.y1 < 676
    assert rect.x0 > 180
    assert formula.text in text
    assert "ground truth" not in text
    assert "where" not in text
    assert "~" not in text


def test_numbered_formula_clip_keeps_multiline_split_glyphs():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    number = line("(4)", 468, 394, 481, 405)
    lines = [
        line("The voxel size is defined as follows.", 135, 321, 480, 333),
        line("i", 196, 339, 205, 350),
        line(r"\left\{", 315, 339, 331, 379),
        line("S(x,y,z) =", 195, 352, 313, 376),
        line(r"\begin {pmatrix} x \\ y \end {pmatrix}", 235, 391, 455, 405),
        number,
        line("where (x,y,z) indicates the coordinates in V = x.", 135, 420, 481, 433),
    ]

    rect, text = _numbered_formula_clip(FakePage(), number, lines)

    assert rect.y0 <= 339
    assert rect.y1 >= 405
    assert rect.y1 < 420
    assert "i" in text.split()
    assert r"\left\{" in text
    assert "where" not in text


def test_numbered_formula_clip_ignores_adjacent_column_equation_and_prose():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    number = line("(2)", 570, 394, 583, 405)
    lines = [
        line("The left column discusses the data.", 40, 350, 290, 361),
        line("The next paragraph explains the result.", 40, 380, 290, 391),
        line("x = y + z", 60, 394, 225, 405),
        line("(1)", 275, 394, 290, 405),
        line("The right column defines the loss.", 325, 345, 583, 356),
        line("L = x + y", 350, 374, 560, 389),
        line("+ z", 390, 394, 430, 405),
        number,
        line("where x is the image feature.", 325, 420, 583, 431),
    ]

    rect, text = _numbered_formula_clip(FakePage(), number, lines)

    assert rect.x0 > 306
    assert rect.y0 < 374
    assert "L = x + y" in text
    assert "(1)" not in text
    assert "x = y + z" not in text


def test_numbered_formula_clip_keeps_full_width_equation_between_columns():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    number = line("(2)", 570, 394, 583, 405)
    lines = [
        line("The left column discusses the data.", 40, 340, 290, 351),
        line("The next paragraph explains the result.", 40, 358, 290, 369),
        line("The right column defines the loss.", 325, 340, 583, 351),
        line("The next paragraph explains the feature.", 325, 358, 583, 369),
        line("L = x + y + z", 120, 394, 550, 405),
        number,
    ]

    rect, text = _numbered_formula_clip(FakePage(), number, lines)

    assert rect.x0 < 120
    assert rect.x1 > 583
    assert "L = x + y + z" in text


def test_formula_candidates_preserve_tight_source_bounds(tmp_path):
    pdf = tmp_path / "formula.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((120, 200), "x = y + z (1)")
    page.insert_text((120, 224), "where x is the image feature.")
    doc.save(pdf)
    doc.close()
    asset = _capture_formula_asset_by_number(pdf, tmp_path, "1")
    assert asset is not None

    pool = _build_asset_candidate_pool(asset, [asset], source_pdf=pdf, work_dir=tmp_path)

    assert pool is not None
    assert len(pool.candidates) == 1
    assert pool.selected.bbox == tuple(asset.rect)
    with Image.open(asset.path) as original, Image.open(pool.selected.image_path) as candidate:
        assert candidate.size == original.size


def test_chinese_title_rewrites_mixed_english_placeholder_title():
    summary = (
        "# complex image restoration论文精读\n\n"
        "## 核心信息\n"
        "- 原文标题: Restore-R1: Efficient Image Restoration Agents via Reinforcement Learning with Multimodal LLM Perceptual Feedback\n"
        "- 中文标题: complex image restoration论文精读\n"
        "- 研究任务: complex image restoration，从同时含有 blur、noise 等多种退化的输入图像中恢复高质量图像\n"
        "- 方法主张: 将图像复原工具调用建模为序列决策问题，用 policy optimization 训练轻量级 agent\n\n"
        "## 摘要\n中文摘要。"
    )

    result = _ensure_chinese_report_title(summary)

    assert result.startswith("# Restore-R1：面向复杂图像复原的工具序列策略学习")
    assert "- 中文标题: Restore-R1：面向复杂图像复原的工具序列策略学习" in result
    assert "complex image restoration论文精读" not in result


def test_normalize_final_sections_removes_reproduction_advice_paragraphs():
    summary = (
        "# 测试论文\n\n"
        "## 核心信息\n"
        "- 原文标题: Test Paper\n"
        "- 中文标题: 测试论文\n\n"
        "## 总结\n"
        "论文直接支持的结论是方法在目标数据集上提升了检测效率。\n\n"
        "复现实验时应重点关注四类细节：输入设置、训练超参数、数据增强和消融配置。\n\n"
        "这些结论仍受实验数据集和部署环境限制。"
    )

    result = _normalize_final_sections(summary)

    assert "复现" not in result
    assert "检测效率" in result
    assert "部署环境限制" in result


def test_table_caption_continuation_skips_interleaved_other_column_lines():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(58, 150, 295, 151)},
                {"rect": fitz.Rect(58, 370, 295, 371)},
            ]

    lines = [
        line("Table 3. Performance comparison across different reward strate-", 58, 72, 295, 82),
        line("350", 333, 74, 343, 83),
        line("AgenticIR", 374, 78, 407, 88),
        line("Ours", 440, 78, 457, 88),
        line("gies. Ours (Ni) denotes the use of the i-th no-reference quality", 58, 84, 295, 93),
        line("assessment model for reward computation. Results are reported", 58, 95, 295, 104),
        line("on Full-reference metrics: F1 (PSNR), F2 (SSIM), F3 (LPIPS),", 58, 106, 295, 115),
        line("and No-reference metrics: N1 (MANIQA), N2 (CLIP-IQA), N3", 58, 117, 295, 126),
        line("(MUSIQ), and N4 (DeQA-Score).", 58, 128, 182, 137),
        line("Full-Reference", 125, 152, 178, 161),
        line("No-Reference", 216, 152, 266, 161),
        line("Rewards", 74, 158, 105, 167),
        line("F1 ↑ F2 ↑ F3 ↓ N1 ↑ N2 ↑ N3 ↑ N4 ↑", 119, 162, 289, 173),
        line("Ours (N1) 18.955 0.602 0.448 0.383 0.476 61.652 3.316", 74, 179, 290, 188),
        line("Ours (N2) 18.340 0.610 0.411 0.332 0.523 60.129 3.230", 74, 190, 290, 199),
        line("Setting II", 60, 230, 69, 264),
        line("Ours (N3) 16.762 0.584 0.422 0.331 0.466 60.711 3.220", 74, 250, 290, 259),
    ]

    caption_text, caption_rect = _caption_text_and_rect(lines, 0, FakePage(), "table")
    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, lines)

    assert "quality" in caption_text
    assert "DeQA-Score" in caption_text
    assert table_rect is not None
    assert "Ours (N1)" in table_text
    assert "Setting II" in table_text
    assert "Ours (N3)" in table_text


def test_local_visual_asset_guard_blocks_header_only_table():
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "header-only-table.png"
        Image.new("RGB", (1200, 300), "white").save(table)
        asset = PaperAsset(
            "table",
            7,
            table,
            "Table 3. Performance comparison",
            text="Rewards | Full-Reference | No-Reference\nF1 ↑ | F2 ↑ | F3 ↓ | N1 ↑",
        )

        issues = _local_visual_asset_issues(1, asset)

    assert any("caption/header" in issue["message"] for issue in issues)


def test_local_visual_asset_guard_accepts_flattened_table_with_numeric_body():
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "page-007-captioned-table-02.png"
        Image.new("RGB", (887, 391), "white").save(table)
        asset = PaperAsset(
            "table",
            7,
            table,
            "Table 2. Success rate for grasp timing control.",
            text=(
                "LINGO Ours(SR) | 0.0 0.0 0.0 84.7 78.0 76.0 | "
                "0.0 0.0 0.0 88.0 75.3 37.3"
            ),
        )

        issues = _local_visual_asset_issues(7, asset)

    assert not any("caption/header" in issue["message"] for issue in issues)


def test_large_complete_table_is_warning_not_blocking_error():
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "page-007-table-02.png"
        Image.new("RGB", (962, 706), "white").save(table)
        asset = PaperAsset(
            "table",
            7,
            table,
            "Table 1. Overall retrieval performance",
            text="BM25 53.34 32.80 38.60\nRobustVisRAG 80.11 73.21 63.82",
        )

        issues = _local_visual_asset_issues(5, asset)

    size_issue = next(issue for issue in issues if "size alone" in issue["message"])
    assert size_issue["severity"] == "warning"
    assert size_issue["confidence"] < 0.7
    assert not any(issue["severity"] == "error" for issue in issues)


def test_report_gate_quarantines_replaceable_bad_key_asset(tmp_path):
    bad_path = tmp_path / "bad-table-1.png"
    peer_path = tmp_path / "good-table-3.png"
    Image.new("RGB", (1200, 180), "white").save(bad_path)
    Image.new("RGB", (1200, 620), "white").save(peer_path)
    assets = [
        PaperAsset("table", 2, bad_path, "Table 1. Context", text="Header only"),
        PaperAsset(
            "table",
            7,
            peer_path,
            "Table 3. Main results",
            text="Method Score Cost\nBaseline 81.2 1.0\nOurs 86.7 0.4",
        ),
    ]
    finding = Finding.create(
        stage="local_guard",
        severity="error",
        confidence=0.98,
        reason_code="table_body_missing",
        human_message="Visual Asset Guard: asset 1 table body is missing",
        asset_id=1,
        provenance=("local:visual-heuristic", "local:text-consistency"),
    )
    verification = VerificationResult(
        False,
        errors=[finding.human_message],
        hard_failures=[
            {
                "type": "table_body_missing",
                "reason_code": "table_body_missing",
                "asset_id": 1,
                "reason": finding.human_message,
            }
        ],
        findings=[finding],
    )
    context = PaperWorkflowContext(
        input_path="paper.pdf",
        output_dir=tmp_path,
        pages=None,
        summary_language="Chinese",
        codex_envs={},
        max_assets=8,
    )
    context.assets = assets
    context.summary = (
        "## 关键结果\n如表1所示，论文给出比较结果。\n[[ASSET:1]]\n\n"
        "表3给出主要数值结果。\n[[ASSET:2]]"
    )
    context.verification = verification
    context.guard_results = [
        GuardResult(
            "Visual Asset Guard",
            status="failed",
            errors=[finding.human_message],
            findings=[finding],
        )
    ]

    quarantined = _quarantine_recoverable_visual_failures(context)

    assert quarantined == {1}
    assert "[[ASSET:1]]" not in context.summary
    assert "表1" not in context.summary
    assert "[[ASSET:2]]" in context.summary
    assert context.verification.hard_failures == []
    assert context.verification.soft_warnings[0]["type"] == "asset_quarantined"
    assert context.guard_results[0].status == "warning"
    assert context.quarantined_asset_ids == {1}

    compiled = _compile_report_asset_references(
        context.summary,
        context.assets,
        excluded_asset_ids=context.quarantined_asset_ids,
    )
    assert "[[ASSET:1]]" not in compiled
    assert "[[ASSET:2]]" in compiled


def test_vertical_figure_recovery_expands_to_vector_body_without_page_artifact(tmp_path):
    pdf_path = tmp_path / "figure.pdf"
    document = fitz.open()
    page = document.new_page(width=400, height=300)
    page.draw_rect(fitz.Rect(-100, 10, 500, 250), color=(0.9, 0.9, 0.9))
    page.draw_rect(fitz.Rect(55, 82, 290, 190), color=(0, 0, 0), width=2)
    page.draw_rect(fitz.Rect(90, 105, 250, 165), color=(0, 0, 0), width=2)
    page.insert_text((55, 215), "Figure 2: Complete pipeline.")
    document.save(pdf_path)
    document.close()

    document = fitz.open(pdf_path)
    try:
        page = document[0]
        asset = PaperAsset(
            "figure",
            1,
            tmp_path / "cropped.png",
            "Figure 2: Complete pipeline.",
            rect=fitz.Rect(55, 145, 290, 192),
            caption_rect=fitz.Rect(55, 204, 290, 225),
        )
        recovered = _expanded_captioned_figure_body_rect(page, asset)
    finally:
        document.close()

    assert recovered is not None
    assert recovered.y0 <= 84
    assert recovered.y0 > 30
    assert recovered.y1 >= 190


def test_local_visual_asset_guard_blocks_formula_with_surrounding_prose():
    with TemporaryDirectory() as tmp:
        formula = Path(tmp) / "bad-formula.png"
        Image.new("RGB", (662, 49), "white").save(formula)
        asset = PaperAsset(
            "formula",
            5,
            formula,
            "Formula screenshot (9)",
            text="L = sum T_s [b,n,c] / sum T_s [b,n,c] (9) As shown in the-art papers",
        )

        issues = _local_visual_asset_issues(1, asset)

    assert any("surrounding prose" in issue["message"] for issue in issues)


def test_local_visual_asset_guard_accepts_latex_command_fragments_in_formula_text(tmp_path):
    formula = tmp_path / "formula.png"
    Image.new("RGB", (662, 49), "white").save(formula)
    asset = PaperAsset(
        "formula",
        5,
        formula,
        "Formula screenshot (18)",
        text=r"\operatorname {Quantile}_{\gamma }(s^c_{i,k}), (18)",
    )

    issues = _local_visual_asset_issues(1, asset)

    assert not any("surrounding prose" in issue["message"] for issue in issues)


def test_trim_formula_edge_fragments_removes_bottom_text_sliver():
    with TemporaryDirectory() as tmp:
        formula = Path(tmp) / "formula.png"
        image = Image.new("L", (300, 90), 255)
        pixels = image.load()
        for y in range(24, 56):
            for x in range(70, 230):
                if (x + y) % 7 == 0:
                    pixels[x, y] = 0
        for y in range(84, 90):
            for x in range(5, 295):
                if x % 4 == 0:
                    pixels[x, y] = 0
        image.convert("RGB").save(formula)

        _trim_formula_edge_fragments(formula)

        with Image.open(formula) as trimmed:
            assert trimmed.height < 88
            assert trimmed.height > 45


def test_trim_formula_edge_fragments_preserves_narrow_math_superscript():
    with TemporaryDirectory() as tmp:
        formula = Path(tmp) / "formula-with-superscript.png"
        image = Image.new("L", (300, 90), 255)
        pixels = image.load()
        for y in range(28, 62):
            for x in range(70, 230):
                if (x + y) % 7 == 0:
                    pixels[x, y] = 0
        for y in range(18, 25):
            for x in range(176, 184):
                pixels[x, y] = 0
        image.convert("RGB").save(formula)

        _trim_formula_edge_fragments(formula)

        with Image.open(formula) as trimmed:
            assert trimmed.height == 90


def test_visual_asset_guard_prioritizes_referenced_tables_for_model_check():
    assets = [
        PaperAsset("figure", 1, Path("figure1.png"), "Fig. 1"),
        PaperAsset("figure", 2, Path("figure2.png"), "Fig. 2"),
        PaperAsset("table", 3, Path("table3.png"), "Table 3", text="A 1 2\nB 3 4"),
    ]
    summary = "[[ASSET:1]]\n[[ASSET:2]]\n[[ASSET:3]]"

    selected = _visual_guard_assets_to_check(summary, assets)

    assert selected[0][0] == 3


def test_visual_asset_failures_are_removable_revision_targets():
    verification = VerificationResult(
        False,
        hard_failures=[
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 4 table crop appears to contain only caption/header or lacks numeric body rows; recapture the full table body before inserting into Word",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 5 generic table crop is unusually large (1156x678); likely includes multiple objects",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 6 truncated_table: 表格主体在截图底部被明显截断，最后一行只露出上半部分，表格内容不完整，不适合插入报告。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 7 missing_table_body: 截图声明为表格且包含 Table 6 caption，但未显示表格主体。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 7 irrelevant_text: 截图主要包含大段正文段落和行内引用，影响作为表格插入报告的阅读。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 8 caption_truncated: 截图底部的 Figure 2 caption 被截断，最后一行在句中结束，作为报告插图会呈现不完整说明。",
            },
        ],
    )

    assert _visual_asset_failure_ids(verification) == {4, 5, 6, 7, 8}


def test_visual_asset_failure_ids_handle_kennerley_visual_guard_regression():
    verification = VerificationResult(
        False,
        hard_failures=[
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 6 missing_table_body: 截图声明为表格且包含 Table 6 caption，但未显示表格主体。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 6 irrelevant_text: 截图主要包含大段正文段落和行内引用，影响作为表格插入报告的阅读。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 2 caption_truncated: 截图底部的 Figure 2 caption 被截断，最后一行在句中结束，作为报告插图会呈现不完整说明。",
            },
        ],
    )

    assert _visual_asset_failure_ids(verification) == {2, 6}


def test_visual_asset_failure_ids_handle_tang_mixed_objects_regression():
    verification = VerificationResult(
        False,
        hard_failures=[
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 6 mixed_objects: 截图中同时包含表格和下方的人脸图像网格，属于两个独立对象混在同一截图中。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 6 type_mismatch: 声明类型为 table，但画面中除表格外还包含显著的图像/figure 内容，影响作为单独表格插入报告。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 7 mixed_objects: 截图中同时包含表格和下方的图像示例网格，属于两个独立对象混在一起，不适合作为单独的 table 插入报告。",
            },
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 7 declared_type_mismatch: 声明类型为 table，但画面除表格外还包含明显的图像/figure 内容，主体不纯。",
            },
        ],
    )

    assert _visual_asset_failure_ids(verification) == {6, 7}


def test_visual_asset_hard_failures_with_asset_ids_are_repairable_by_default():
    verification = VerificationResult(
        False,
        hard_failures=[
            {
                "type": "guard_failure",
                "reason": "Visual Asset Guard: asset 9 newly_named_visual_defect: future visual model wording should still drop the bad screenshot.",
            },
        ],
    )

    assert _visual_asset_failure_ids(verification) == {9}


def test_drop_bad_assets_rewrites_remaining_markers():
    assets = [
        PaperAsset("figure", 1, Path("figure1.png"), "Fig. 1"),
        PaperAsset("table", 2, Path("table2.png"), "Table 1"),
        PaperAsset("figure", 3, Path("figure3.png"), "Fig. 2"),
        PaperAsset("table", 4, Path("bad-table4.png"), "Table 2"),
        PaperAsset("table", 5, Path("bad-table5.png"), "Table 3"),
        PaperAsset("figure", 6, Path("figure6.png"), "Fig. 4"),
    ]
    summary = (
        "## 方法主线\n"
        "[[ASSET:1]]\n"
        "表2说明工具集合。\n"
        "[[ASSET:4]]\n"
        "表3说明结果。\n"
        "[[ASSET:5]]\n"
        "图4仍然有效。\n"
        "[[ASSET:6]]\n"
    )

    rewritten, kept_assets = _drop_assets_and_rewrite_markers(summary, assets, {4, 5})

    assert [asset.path.name for asset in kept_assets] == [
        "figure1.png",
        "table2.png",
        "figure3.png",
        "figure6.png",
    ]
    assert "[[ASSET:4]]" in rewritten
    assert "figure6.png" == kept_assets[3].path.name
    assert "[[ASSET:5]]" not in rewritten
    assert "表2说明工具集合" in rewritten


def test_recapture_critical_visual_asset_preserves_asset_id():
    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        pdf_path = temp_path / "paper.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.save(pdf_path)
        doc.close()

        Image.new("RGB", (800, 600), "blue").save(temp_path / "figure1.png")
        Image.new("RGB", (800, 600), "blue").save(temp_path / "figure1-recaptured.png")
        original = PaperAsset(
            "figure",
            1,
            temp_path / "figure1.png",
            "Figure 1. Truncated caption",
            rect=fitz.Rect(10, 10, 200, 200),
        )
        replacement = PaperAsset(
            "figure",
            1,
            temp_path / "figure1-recaptured.png",
            "Figure 1. Complete caption.",
            rect=fitz.Rect(10, 10, 200, 200),
        )
        context = PaperWorkflowContext(
            input_path=str(pdf_path),
            output_dir=temp_path,
            pages=None,
            summary_language="中文",
            codex_envs={},
            max_assets=13,
        )
        context.pdf_path = pdf_path
        context.work_dir = temp_path
        context.assets = [original]
        context.summary = "[[ASSET:1]]"
        context.revision_attempts = 1

        with patch(
            "paper_agent.paper_summary._capture_captioned_figures",
            return_value=[replacement],
        ):
            repaired_ids = _recapture_critical_visual_assets(context, {1})

        assert repaired_ids == {1}
        assert context.assets == [replacement]


def test_recapture_does_not_report_success_for_identical_geometry_and_content():
    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        pdf_path = temp_path / "paper.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.save(pdf_path)
        doc.close()

        original = PaperAsset(
            "table",
            1,
            temp_path / "table1.png",
            "Table 1. Results.",
            text="Method | Score\nRAAS | 60.87",
            rect=fitz.Rect(10, 10, 200, 200),
        )
        identical = PaperAsset(
            "table",
            1,
            temp_path / "repair" / "table1.png",
            "Table 1. Results.",
            text="Method | Score\nRAAS | 60.87",
            rect=fitz.Rect(10, 10, 200, 200),
        )
        context = PaperWorkflowContext(
            input_path=str(pdf_path),
            output_dir=temp_path,
            pages=None,
            summary_language="中文",
            codex_envs={},
            max_assets=13,
        )
        context.pdf_path = pdf_path
        context.work_dir = temp_path
        context.assets = [original]

        with patch(
            "paper_agent.paper_summary._capture_captioned_tables",
            return_value=[identical],
        ):
            repaired_ids = _recapture_critical_visual_assets(context, {1})

        assert repaired_ids == set()
        assert context.assets == [original]


def test_formula_reference_keeps_original_paper_number():
    text = (
        "公式 13 给出模态贡献的融合方式：C_m = (1−α) I_intra,m + α I_inter,m，"
        "其中 α ∈ [0,1]。这表示每个模态的最终贡献由两部分决定，如公式13所示。"
    )
    labels = ["公式 2"]

    assert _sync_inline_asset_references(text, labels) == text
    assert _missing_asset_references(text, labels) == []
    assert _with_asset_references(text, labels) == text


def test_formula_marker_is_not_inserted_without_explicit_numbered_reference():
    assets = [
        PaperAsset("figure", 1, Path("figure1.png"), "Figure 1. Overview"),
        PaperAsset("figure", 1, Path("figure2.png"), "Figure 2. Framework"),
        PaperAsset("formula", 1, Path("formula2.png"), "Formula screenshot (2)", text="Y = X (2)"),
    ]
    summary = "## 方法主线\n相关公式的工程含义是把恢复过程改写为工具选择问题。"

    result = _ensure_asset_markers(summary, assets)

    assert "[[ASSET:3]]" not in result
    assert "[[ASSET:1]]" in result


def test_ensure_asset_markers_inserts_marker_after_plain_critical_table_reference():
    assets = [PaperAsset("table", 1, Path("table1.png"), "Table 1. Main results")]
    summary = "## 关键结果\n表1汇总了主要实验结果，能直接支撑论文的效率结论。\n"

    result = _ensure_asset_markers(summary, assets)

    assert "表1汇总了主要实验结果，能直接支撑论文的效率结论。\n[[ASSET:1]]" in result
    assert _asset_guard(result, assets).status == "passed"


def test_ensure_asset_markers_inserts_marker_after_plain_critical_figure_reference():
    assets = [
        PaperAsset("figure", 1, Path("figure1.png"), "Figure 1. Overview"),
        PaperAsset("figure", 1, Path("figure2.png"), "Figure 2. Framework"),
    ]
    summary = "## 方法主线\nFigure 2 展示了整体框架，图1给出了问题设置。\n"

    result = _ensure_asset_markers(summary, assets)

    assert "[[ASSET:1]]" in result
    assert "[[ASSET:2]]" in result
    assert _asset_guard(result, assets).status == "passed"


def test_formula_marker_is_inserted_after_plain_formula_reference():
    assets = [
        PaperAsset("formula", 6, Path("formula1.png"), "Formula screenshot", text="R(I_H) = score (1)"),
    ]
    summary = "## 方法主线\n公式1用于定义终端恢复结果的 hybrid reward。\n"

    result = _ensure_asset_markers(summary, assets)

    assert "公式1用于定义终端恢复结果的 hybrid reward。\n[[ASSET:1]]" in result


def test_key_formula_markers_match_compact_chinese_references():
    assets = [
        PaperAsset("formula", 1, Path("formula-4.png"), "公式 4 截图", text="x = y (4)"),
        PaperAsset("formula", 1, Path("formula-8.png"), "公式 8 截图", text="x = y (8)"),
    ]
    summary = (
        "## 方法主线\n### 关键公式\n"
        "公式4说明前景抑制。\n\n公式8说明坐标监督。"
    )

    result = _ensure_key_formula_markers(summary, assets)

    body = _subsection_body(result, "关键公式")
    assert body.count("[[ASSET:1]]") == 1
    assert body.count("[[ASSET:2]]") == 1


def test_key_formula_markers_match_case_variant_asset_label():
    assets = [
        PaperAsset("formula", 6, Path("formula-2d.png"), "关键公式截图", text="(2d)"),
    ]
    summary = "### 关键公式\n如公式2d所示，负责提供深度线索。\n"

    result = _ensure_key_formula_markers(summary, assets)

    assert "如公式2d所示，负责提供深度线索。\n[[ASSET:1]]" in result
    assert _asset_guard(result, assets).status == "passed"


def test_asset_guard_classifies_formula_marker_gap_as_missing_marker_only():
    assets = [
        PaperAsset("formula", 6, Path("formula-2d.png"), "关键公式截图", text="(2d)"),
    ]
    summary = "### 关键公式\n如公式2d所示，负责提供深度线索。\n"

    result = _asset_guard(summary, assets)

    reason_codes = {finding.reason_code for finding in result.findings}
    assert "missing_asset_marker" in reason_codes
    assert "missing_critical_asset" not in reason_codes
    assert any(
        finding.asset_id == 1 and finding.reason_code == "missing_asset_marker"
        for finding in result.findings
    )


def test_compiler_keeps_formula_markers_next_to_equation_references():
    assets = [
        PaperAsset("formula", 6, Path("formula-1.png"), "公式 1 截图"),
        PaperAsset("formula", 6, Path("formula-2.png"), "公式 2 截图"),
    ]
    summary = (
        "## 方法主线\n### 关键公式\n"
        "论文的 Equation 1 定义文本生成目标。\n"
        "其工程含义是把质量分析接入图像处理链路。\n\n"
        "论文的 Equation 2 定义图像复原目标。\n"
        "其工程含义是从噪声状态恢复图像。\n"
    )

    compiled = _compile_report_asset_references(summary, assets)

    assert "Equation 1 定义文本生成目标。\n[[ASSET:1]]" in compiled
    assert "Equation 2 定义图像复原目标。\n[[ASSET:2]]" in compiled
    assert _asset_guard(compiled, assets).status == "passed"


def test_compiler_keeps_formula_markers_when_report_has_no_key_formula_section():
    assets = [
        PaperAsset("formula", 7, Path("formula-4.png"), "公式 4 截图", text="x = y (4)"),
        PaperAsset("formula", 8, Path("formula-8.png"), "公式 8 截图", text="x = y (8)"),
        PaperAsset("formula", 9, Path("formula-9.png"), "公式 9 截图", text="x = y (9)"),
        PaperAsset("formula", 9, Path("formula-10.png"), "公式 10 截图", text="x = y (10)"),
        PaperAsset("formula", 9, Path("formula-11.png"), "公式 11 截图", text="x = y (11)"),
    ]
    summary = (
        "## 方法主线\n"
        "Equation (4) controls style injection.\n"
        "Equation (8) converts the proposal map to a bounded weight.\n"
        "Equation (9) weights the spatial discriminator.\n"
        "Equation (10) combines source and target alignment.\n"
        "Equation (11) defines the joint objective.\n"
        "## 关键结果\n结果稳定。"
    )

    compiled = _compile_report_asset_references(summary, assets)

    for asset_id in range(1, 6):
        assert f"[[ASSET:{asset_id}]]" in compiled
    assert _asset_guard(compiled, assets).status == "passed"


def test_asset_markers_are_rewritten_by_stable_identity_after_reordering():
    previous = [
        PaperAsset("table", 11, Path("table1.png"), "Table 1. Main results"),
        PaperAsset("formula", 8, Path("formula4.png"), "公式 4 截图", text="x = y (4)"),
    ]
    current = [previous[1], previous[0]]
    summary = "## 关键结果\n[[ASSET:1]]\n## 方法主线\n公式4说明方法。\n[[ASSET:2]]"

    rewritten = _rewrite_asset_markers_after_asset_mutation(summary, previous, current)

    assert "[[ASSET:2]]" in rewritten
    assert "[[ASSET:1]]" in rewritten
    assert rewritten.count("[[ASSET:") == 2


def test_invalid_asset_markers_are_removed_before_asset_guard():
    assets = [PaperAsset("figure", 1, Path("figure.png"), "Figure 1. Overview")]

    compiled = _compile_report_asset_references(
        "## 方法主线\n图1展示框架。\n[[ASSET:1]]\n[[ASSET:15]]",
        assets,
    )

    assert "[[ASSET:15]]" not in compiled
    assert _asset_guard(compiled, assets).status == "passed"


def test_referenced_formula_alignment_replaces_unused_formula_under_full_budget(tmp_path):
    assets = [
        PaperAsset("formula", 1, tmp_path / "formula-4.png", "公式 4 截图", text="x = y (4)"),
        PaperAsset("formula", 1, tmp_path / "formula-12.png", "公式 12 截图", text="x = y (12)"),
        PaperAsset("formula", 1, tmp_path / "formula-5.png", "公式 5 截图", text="x = y (5)"),
    ]
    summary = (
        "## 方法主线\n### 关键公式\n"
        "公式4说明前景抑制。公式12说明偏移预测。公式18说明坐标监督。"
    )
    replacement = PaperAsset(
        "formula", 2, tmp_path / "formula-18.png", "公式 18 截图", text="x = y (18)"
    )
    with patch(
        "paper_agent.paper_summary._capture_formula_asset_by_number",
        return_value=replacement,
    ):
        _align_referenced_formula_assets(
            summary,
            assets,
            source_pdf=tmp_path / "paper.pdf",
            work_dir=tmp_path,
            max_assets=3,
        )

    assert [_formula_asset_number(asset) for asset in assets] == ["4", "12", "18"]


def test_referenced_formula_alignment_keeps_all_explicit_evidence_when_budget_is_full(tmp_path):
    assets = [
        PaperAsset("formula", 1, tmp_path / "formula-4.png", "公式 4 截图", text="x = y (4)"),
        PaperAsset("formula", 1, tmp_path / "formula-12.png", "公式 12 截图", text="x = y (12)"),
        PaperAsset("formula", 1, tmp_path / "formula-5.png", "公式 5 截图", text="x = y (5)"),
    ]
    summary = (
        "## 方法主线\n### 关键公式\n"
        "公式4说明前景抑制。公式12说明偏移预测。公式5说明置信度。公式18说明坐标监督。"
    )
    replacement = PaperAsset(
        "formula", 2, tmp_path / "formula-18.png", "公式 18 截图", text="x = y (18)"
    )
    with patch(
        "paper_agent.paper_summary._capture_formula_asset_by_number",
        return_value=replacement,
    ):
        _align_referenced_formula_assets(
            summary,
            assets,
            source_pdf=tmp_path / "paper.pdf",
            work_dir=tmp_path,
            max_assets=3,
        )

    assert [_formula_asset_number(asset) for asset in assets] == ["4", "12", "5", "18"]


def test_critical_asset_references_cover_all_explicit_numbered_objects():
    keys = _critical_referenced_asset_keys_in_text(
        "如图6所示，表4给出结果；Equation 21 定义阈值，公式18用于相似度计算。"
    )

    assert {("figure", "6"), ("table", "4"), ("formula", "21"), ("formula", "18")} <= keys


def test_key_sections_require_recall_for_all_explicit_figures_and_tables():
    keys = _critical_referenced_asset_keys(
        "## 关键结果\n如表3所示，图4进一步显示了批大小实验。"
    )

    assert {("table", "3"), ("figure", "4")} <= keys


def test_formula_assets_are_available_to_critical_asset_reconciliation(tmp_path):
    asset = PaperAsset("formula", 1, tmp_path / "formula-18.png", "公式 18 截图", text="x = y (18)")

    assert _critical_asset_key_map([asset]) == {("formula", "18"): 1}


def test_numbered_formula_is_never_treated_as_quarantinable_optional_asset(tmp_path):
    asset = PaperAsset("formula", 1, tmp_path / "formula-18.png", "公式 18 截图", text="x = y (18)")

    assert _is_critical_asset(asset)


def test_referenced_formula_alignment_replaces_marked_unnumbered_formula_slot(tmp_path):
    assets = [
        PaperAsset(
            "formula",
            5,
            tmp_path / "fragment.png",
            "关键公式截图：原文公式本体见截图",
            text="Otherwise, Sstru = 1.",
        ),
    ]
    summary = "## 方法主线\n### 关键公式\n公式1定义光线传播。\n[[ASSET:1]]"
    replacement = PaperAsset(
        "formula",
        5,
        tmp_path / "formula-1.png",
        "公式 1 截图：原文公式本体见截图，正文解释变量含义和工程作用",
        text="u'_i = n_i u_i - y_i(n'_i - n_i)c_i (1)",
    )

    with patch(
        "paper_agent.paper_summary._capture_formula_asset_by_number",
        return_value=replacement,
    ):
        result = _align_referenced_formula_assets(
            summary,
            assets,
            source_pdf=tmp_path / "paper.pdf",
            work_dir=tmp_path,
            max_assets=1,
        )

    assert result == summary
    assert len(assets) == 1
    assert _formula_asset_number(assets[0]) == "1"
    assert assets[0].text.endswith("(1)")


def test_missing_formula_capture_routes_to_numbered_formula_scanner(tmp_path):
    context = PaperWorkflowContext(
        input_path="paper.pdf",
        output_dir=tmp_path,
        pages=None,
        summary_language="Chinese",
        codex_envs={},
        max_assets=13,
    )
    context.pdf_path = tmp_path / "paper.pdf"
    context.work_dir = tmp_path / "assets"
    expected = PaperAsset(
        "formula",
        3,
        tmp_path / "formula-2.png",
        "公式 2 截图",
        text="y = x (2)",
    )

    with (
        patch("paper_agent.paper_summary._capture_formula_asset_by_number", return_value=expected) as capture,
        patch("paper_agent.paper_summary._capture_captioned_tables") as tables,
    ):
        result = _capture_missing_asset_by_label(context, ("formula", "2"))

    assert result is expected
    capture.assert_called_once_with(context.pdf_path, tmp_path / "assets" / "repair-assets" / "formula-2", "2")
    tables.assert_not_called()


def test_numbered_formula_scanner_captures_real_source_equation(tmp_path):
    source = tmp_path / "paper.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 120), "y = x + 1                                      (1)")
    document.save(source)
    document.close()

    asset = _capture_formula_asset_by_number(source, tmp_path / "assets", "1")

    assert asset is not None
    assert asset.kind == "formula"
    assert _formula_asset_number(asset) == "1"
    assert asset.path.exists()


def test_unanchored_formula_number_is_reconciled_before_asset_guard(tmp_path):
    source = tmp_path / "paper.pdf"
    document = fitz.open()
    document.new_page()
    document.save(source)
    document.close()
    assets = [
        PaperAsset(
            "formula",
            1,
            tmp_path / "metric-header.png",
            "关键公式截图",
            text="k-ball coverage, k=5 ↑",
        )
    ]
    summary = (
        "## 方法主线\n### 关键公式\n"
        "公式1定义旋转不变 IoU。\n\n"
        "[[ASSET:1]]\n\n"
        "公式1的工程含义是消除全局旋转歧义。\n\n"
        "## 关键结果\n正文结果。"
    )

    with patch("paper_agent.paper_summary._capture_formula_asset_by_number", return_value=None):
        result = _compile_report_asset_references(
            summary,
            assets,
            source_pdf=source,
            work_dir=tmp_path / "assets",
            max_assets=1,
            formula_candidates=["k-ball coverage, k=5 ↑"],
        )

    assert "公式1" not in result
    assert "[[ASSET:1]]" not in _subsection_body(result, "关键公式")
    assert "原文没有给出可独立截取的编号公式或显示方程" not in result
    assert "未给出可核验的对应编号公式" in result
    assert _asset_guard(result, assets, ["k-ball coverage, k=5 ↑"]).status == "passed"


def test_unresolved_formula_reference_in_method_section_is_reconciled(tmp_path):
    source = tmp_path / "paper.pdf"
    document = fitz.open()
    document.new_page()
    document.save(source)
    document.close()
    assets = [
        PaperAsset("formula", 1, tmp_path / "formula-4.png", "公式 4 截图", text="x = y (4)"),
    ]
    summary = (
        "## 方法主线\n"
        "公式5描述运行时特征，并用于后续预测。\n\n"
        "## 关键结果\n结果支持论文结论。"
    )

    with patch("paper_agent.paper_summary._capture_formula_asset_by_number", return_value=None):
        result = _compile_report_asset_references(
            summary,
            assets,
            source_pdf=source,
            work_dir=tmp_path / "assets",
            max_assets=13,
        )

    assert "公式5" not in result
    assert "该定义描述运行时特征" in result or "原文正文描述运行时特征" in result
    assert _asset_guard(result, assets).status == "passed"


def test_result_table_marker_is_added_when_table_was_marked_in_another_section():
    assets = [PaperAsset("table", 1, Path("table1.png"), "Table 1. Detector settings")]
    summary = (
        "## 数据与任务定义\n表1给出检测器配置。\n[[ASSET:1]]\n\n"
        "## 关键结果\n表1中的配置用于比较不同检测器。\n"
    )

    result = _compile_report_asset_references(summary, assets)

    assert "[[ASSET:1]]" in _section_body(result, "关键结果")


def test_table_metric_header_is_not_a_formula_candidate():
    metric_header = "k-ball coverage, k=5 ↑"

    assert _formula_candidate_is_noise(metric_header)
    assert _extract_formula_candidates(metric_header) == []


def test_stacked_table_capture_stops_after_previous_multiline_caption():
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    lines = [
        line("Table 1: Reliability Metrics: Execution Success", 54, 415, 297, 424),
        line("Success (R2) and Simulation Success (R3).", 54, 425, 211, 434),
        line("Table 2: Design Quality Metrics: Safety Factor", 54, 509, 297, 518),
        line("and Constraint Compliance.", 54, 519, 220, 528),
    ]

    isolated, _text = _isolate_stacked_table_rect(
        page,
        fitz.Rect(54, 509, 297, 528),
        fitz.Rect(54, 339, 297, 497),
        "table text",
        lines,
    )
    document.close()

    assert isolated.y0 == 438
    assert isolated.y1 == 497


def test_formula_evidence_disclosures_are_deduplicated():
    summary = (
        "### 关键公式\n"
        "原文没有给出可独立截取的编号公式或显示方程。\n"
        "原文在正文中说明上述指标，但未给出可核验的对应编号公式，因此不展示公式截图。"
    )

    result = _deduplicate_formula_evidence_disclosures(summary)

    assert "原文没有给出可独立截取的编号公式或显示方程" in result
    assert "原文在正文中说明上述指标" not in result


def test_formula_block_text_ignores_adjacent_column_touching_crop_edge():
    rect = fitz.Rect(50, 580, 308, 635)
    lines = [
        line("u'_i = n_i u_i - y_i phi_i", 74, 583, 178, 604),
        line("(1)", 278, 592, 290, 602),
        line("Adjacent-column prose must not be included.", 307.4, 588, 542, 598),
    ]

    text = _formula_block_text(lines, rect)

    assert "u'_i" in text
    assert "(1)" in text
    assert "Adjacent-column" not in text


def test_key_formula_markers_are_relocated_from_stale_asset_ids():
    assets = [
        PaperAsset("table", 1, Path("table.png"), "Table 1. Main results", text="1 2"),
        PaperAsset("formula", 1, Path("formula4.png"), "公式 4 截图", text="x = y (4)"),
        PaperAsset("formula", 1, Path("formula12.png"), "公式 12 截图", text="x = y (12)"),
    ]
    summary = (
        "## 方法主线\n### 关键公式\n"
        "#### 公式4：前景抑制\n公式4用于削弱查询前景响应。\n\n"
        "#### 公式12：偏移预测\n公式12用于生成候选偏移。\n\n"
        "## 关键结果\n表1给出主结果。\n[[ASSET:2]]"
    )

    result = _ensure_key_formula_markers(summary, assets)
    formula_body = _subsection_body(result, "关键公式")

    assert "[[ASSET:2]]" in formula_body
    assert "[[ASSET:3]]" in formula_body
    assert "[[ASSET:2]]" not in _section_body(result, "关键结果")


def test_key_results_get_a_table_marker_even_when_model_omits_it():
    assets = [
        PaperAsset("table", 1, Path("table1.png"), "Table 1. Main results", text="1 2"),
        PaperAsset("table", 1, Path("table2.png"), "Table 2. Ablation", text="1 2"),
    ]
    summary = "## 关键结果\n主要结果显示方法优于基线。\n"

    result = _ensure_primary_result_table_marker(summary, assets)

    assert "[[ASSET:1]]" in _section_body(result, "关键结果")
    assert _asset_guard(result, assets).status == "passed"


def test_report_asset_compiler_restores_marker_removed_by_model_rewrite():
    assets = [
        PaperAsset("table", 4, Path("table1.png"), "Table 1. Benchmark circuits"),
        PaperAsset("table", 5, Path("table2.png"), "Table 2. Parameters"),
    ]
    rewritten = (
        "## 关键结果\n"
        "表1列出了评测电路和资源边界。\n\n"
        "表2给出了搜索参数。\n"
        "[[ASSET:2]]\n"
    )

    compiled = _compile_report_asset_references(rewritten, assets)

    assert "表1列出了评测电路和资源边界。\n[[ASSET:1]]" in compiled
    assert compiled.count("[[ASSET:2]]") == 1
    assert _asset_guard(compiled, assets).status == "passed"


def test_report_asset_compiler_preserves_parenthesized_formula_markers_with_image_words():
    assets = [PaperAsset("formula", 1, Path("formula.png"), "公式 1 截图", text="x = y (1)")]
    for label in ("公式（1）", "公式(1)", "公式（一）", "Equation (1)", "Eq. (1)", "Formula (I)"):
        draft = "## 方法主线\n### 关键公式\n" + label + "解释图像和图片特征。\n[[ASSET:1]]"
        compiled = _compile_report_asset_references(draft, assets)

        assert compiled.count("[[ASSET:1]]") == 1, label
        assert _asset_guard(compiled, assets).status == "passed", label
        assert _compile_report_asset_references(compiled, assets) == compiled, label

    mismatch = "图2解释图像特征。\n[[ASSET:1]]"
    assert "[[ASSET:1]]" not in _remove_mismatched_asset_markers(mismatch, assets)


def test_figure_crop_without_lower_candidate_still_trims_front_matter():
    page = fitz.Page
    original = fitz.Rect(10, 10, 100, 90)
    trimmed = fitz.Rect(10, 45, 100, 90)
    with patch(
        "paper_agent.paper_summary._visual_rect_for_caption_direction",
        side_effect=[original, None],
    ), patch(
        "paper_agent.paper_summary._trim_figure_region_by_upper_page_text",
        return_value=trimmed,
    ) as trim:
        result = _visual_rect_for_caption(page, fitz.Rect(10, 91, 100, 110), [])

    assert result == trimmed
    trim.assert_called_once()


def test_formula_caption_identity_accepts_generated_chinese_caption():
    asset = PaperAsset(
        "formula",
        4,
        Path("formula4.png"),
        "公式 4 截图：原文公式本体见截图，正文解释变量含义和工程作用",
        text="x = y (4)",
    )

    assert _visual_caption_identity(asset)


def test_formula_caption_identity_can_use_formula_body_syntax():
    asset = PaperAsset(
        "formula",
        4,
        Path("formula.png"),
        "关键数学关系截图",
        text="L = sum_i p_i log(q_i)",
    )

    assert _visual_caption_identity(asset)


def test_formula_text_is_suppressed_when_formula_screenshot_exists():
    assets = [PaperAsset("formula", 3, Path("formula.png"), "关键公式截图：quality score")]
    summary = (
        "## 方法主线\n"
        "### 关键公式\n"
        "公式 1 定义了 4KAgent 自动选择放大倍率的规则：s = min({s ∈ 2, 4, 8, 16 | max(HI, WI) * s ≥ 4000} ∪ {16})。其中 HI 和 WI 是输入图像的高和宽。\n"
        "[[ASSET:1]]\n"
        "公式 2 为 Qs(Ti(Ik−1)) = H(Ti(Ik−1, CI)) + Qnr(Ti(Ik−1))/4，其中 H 表示 HPSv2。\n"
        "公式 4 的核心选择规则可写为：Ik = arg max(T1(Ik−1), T2(Ik−1), ..., TN(Ik−1))，即从候选输出中选择质量分数最高者。\n"
    )

    result = _suppress_formula_text_when_assets_present(summary, assets)

    assert "[[ASSET:1]]" in result
    assert "输入图像的高和宽" in result
    assert "HPSv2" in result
    assert "质量分数最高者" in result
    assert "s = min" not in result
    assert "Qs(" not in result
    assert "Qnr(" not in result
    assert "arg max" not in result
    assert "≥" not in result
    assert "为，其中" not in result
    assert "规则：其中" not in result


def test_formula_text_is_kept_without_formula_screenshot():
    summary = "公式 2 为 Qs(Ti(Ik−1)) = H(Ti(Ik−1, CI)) + Qnr(Ti(Ik−1))/4，其中 H 表示 HPSv2。"

    assert _suppress_formula_text_when_assets_present(summary, []) == summary


def test_formula_suppression_does_not_strip_non_formula_code_spans():
    assets = [PaperAsset("formula", 3, Path("formula.png"), "关键公式截图")]
    summary = "Profile 使用 `ExpSR-s4-F`、`ExpSR-s4-P` 和 `GenSR-s4-P` 三种设置对比。"

    result = _suppress_formula_text_when_assets_present(summary, assets)

    assert "ExpSR-s4-F" in result
    assert "ExpSR-s4-P" in result
    assert "GenSR-s4-P" in result


def test_formula_asset_context_does_not_leak_latex_or_ocr_text():
    assets = [
        PaperAsset(
            "formula",
            2,
            Path("formula.png"),
            "关键公式截图：原文公式本体见截图",
            text="Qs(Ti(Ik−1)) = H(Ti(Ik−1, CI)) + Qnr(Ti(Ik−1))/4",
            latex=r"Q_s(T_i(I_{k-1})) = H(T_i(I_{k-1}, C_I)) + Q_{nr}(T_i(I_{k-1}))/4",
        )
    ]

    context = _asset_context(assets, text_preview_chars=500, latex_preview_chars=800)

    assert "[[ASSET:1]]" in context
    assert "公式截图" in context
    assert "Qs(" not in context
    assert "Q_s" not in context
    assert "TexTeller" not in context


def test_figure_caption_period_stops_before_following_body_text():
    assert _figure_caption_continuation_is_body_text(
        "Fig. 4. Degradation-aware accuracy of MLLMs on Q-Bench.",
        "restoration operations in the subsequent iteration lead to an improvement.",
    )


def test_page_sized_graphic_region_is_ignored_as_artifact():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    assert _graphic_region_is_page_artifact(FakePage(), fitz.Rect(-120, -70, 696, 443))
    assert not _graphic_region_is_page_artifact(FakePage(), fitz.Rect(48, 44, 562, 372))


def test_tight_above_figure_wins_over_larger_below_body_region():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_text(self, *_args, **_kwargs):
            return {"blocks": []}

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(318, 410, 575, 545)},
                {"rect": fitz.Rect(318, 560, 575, 750)},
            ]

    caption = fitz.Rect(312, 547, 564, 555)
    lines = [TextLine("Fig. 5. The superiority of Q-Agent.", caption)]

    above = _visual_rect_for_caption_direction(FakePage(), caption, lines, "above")
    below = _visual_rect_for_caption_direction(FakePage(), caption, lines, "below")
    selected = _visual_rect_for_caption(FakePage(), caption, lines)

    assert above is not None and below is not None
    assert selected == above


def test_docx_image_sizing_enlarges_formula_and_table_assets():
    with TemporaryDirectory() as tmp:
        formula = Path(tmp) / "formula.png"
        table = Path(tmp) / "table.png"
        Image.new("RGB", (515, 21), "white").save(formula)
        Image.new("RGB", (482, 281), "white").save(table)

        formula_cx, _formula_cy = _image_size_emu(formula, "formula")
        table_cx, _table_cy = _image_size_emu(table, "table")

    assert formula_cx >= int(3.8 * 914400)
    assert table_cx >= int(5.6 * 914400)


def test_docx_image_sizing_does_not_over_enlarge_low_resolution_tables():
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "tiny-table.png"
        Image.new("RGB", (286, 169), "white").save(table)

        table_cx, _table_cy = _image_size_emu(table, "table")

    assert table_cx < int(4.2 * 914400)


def test_docx_image_sizing_uses_pdf_rect_for_small_tables():
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "high-dpi-small-table.png"
        Image.new("RGB", (570, 337), "white").save(table)

        table_cx, _table_cy = _image_size_emu(table, "table", fitz.Rect(345, 590, 477, 646))

    assert int(3.7 * 914400) <= table_cx <= int(4.1 * 914400)


def test_docx_image_sizing_caps_tall_figures_to_page_content_height():
    with TemporaryDirectory() as tmp:
        figure = Path(tmp) / "tall-figure.png"
        Image.new("RGB", (720, 1215), "white").save(figure)

        width_emu, height_emu = _image_size_emu(figure, "figure")

    assert height_emu <= int(9.75 * 914400)
    assert width_emu < int(6.2 * 914400)
    assert abs((width_emu / height_emu) - (720 / 1215)) < 0.001


def test_local_visual_asset_guard_blocks_low_resolution_table():
    with TemporaryDirectory() as tmp:
        table = Path(tmp) / "tiny-table.png"
        Image.new("RGB", (286, 169), "white").save(table)
        asset = PaperAsset("table", 10, table, "Table 2: Efficiency analysis")

        issues = _local_visual_asset_issues(1, asset)

    assert any("resolution is too low" in issue["message"] for issue in issues)


def test_inline_math_prose_is_not_formula_asset_candidate():
    prose = "c \u2208 C, the planner pi conditions on the concatenated input"
    parameter_sentence = "c = 0.8, eta = 0.55, zeta = 0.7, and distance penalty alpha = 0.05. Experiments"
    standalone_formula = r"\ma t hcal {C} ( \tau _i) = R_{\max}(\tau_i) - \alpha \|\mathbf {f}_q - \mathbf {f}_i\|_2, (2)"

    assert _formula_anchor_score(prose) == 0
    assert _formula_anchor_score(parameter_sentence) == 0
    assert _formula_anchor_score(standalone_formula) > 0
    assert _formula_anchor_score("human-aligned aesthetics [54] and no-reference IQA") == 0
    assert _formula_candidate_is_noise(prose)
    assert not _is_formula_continuation_line("If F(k) != empty and k < Kmax, the planner uses F(k).")


def test_table_rect_tightens_to_detected_horizontal_borders():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(300, 110, 560, 111)},
                {"rect": fitz.Rect(300, 190, 560, 191)},
            ]

    wide_rect = fitz.Rect(40, 100, 570, 205)

    tightened = _tighten_table_rect_to_borders(FakePage(), wide_rect)

    assert tightened.x0 == 300
    assert tightened.x1 == 560


def test_table_rect_keeps_text_line_crossing_bottom_border():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(300, 110, 560, 111)},
                {"rect": fitz.Rect(300, 190, 560, 191)},
            ]

        def get_text(self, mode):
            return {
                "blocks": [
                    {"lines": [{"bbox": (300, 200, 560, 215)}]},
                    {"lines": [{"bbox": (300, 240, 560, 255)}]},
                ]
            }

    tightened = _tighten_table_rect_to_borders(FakePage(), fitz.Rect(40, 100, 570, 205))

    assert tightened.y1 == 216


def test_right_column_table_caption_does_not_absorb_left_column_body_text():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(345, 596, 478, 597)},
                {"rect": fitz.Rect(345, 646, 478, 647)},
            ]

    lines = [
        line("Efficiency Analysis. Table 2 evaluates ef-", 135, 548, 332, 558),
        line("Table 2: Efficiency analysis on the", 342, 566, 481, 578),
        line("and tool calls per image. SEAR balances fi-", 135, 572, 332, 581),
        line("Group B dataset [64].", 342, 577, 430, 589),
        line("Method PSNR Time Tool Calls", 346, 597, 478, 606),
        line("AgenticIR, SEAR improves PSNR by 0.42", 135, 607, 332, 617),
        line("AgenticIR 21.72 1.09 6.11", 346, 610, 478, 619),
        line("dB with limited runtime and tool overhead.", 135, 619, 332, 629),
        line("4KAgent 21.54 2.55 8.26", 346, 622, 478, 631),
        line("SEAR also outperforms 4KAgent in restora-", 135, 631, 332, 641),
        line("SEAR 22.13 1.98 8.15", 346, 634, 478, 643),
    ]

    caption_text, caption_rect = _caption_text_and_rect(lines, 1, FakePage(), "table")
    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, lines)

    assert "tool calls per image" not in caption_text
    assert "Group B dataset" in caption_text
    assert "improves PSNR" not in table_text
    assert "AgenticIR 21.72" in table_text
    assert table_rect is not None
    assert table_rect.x0 >= 340


def test_bordered_table_locator_recovers_both_caption_layouts_from_real_pdf(tmp_path):
    pdf_path = tmp_path / "bordered-tables.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    page.draw_line((72, 110), (546, 110), width=1)
    page.draw_line((72, 140), (546, 140), width=1)
    page.insert_text((90, 125), "Method     Score     Cost")
    page.insert_text((90, 160), "Ours       92.1      0.4")
    page.draw_line((72, 210), (546, 210), width=1)
    page.insert_text((90, 230), "Table 1. Caption below the table.")
    page.insert_text((90, 270), "Table 2. Caption above the table.")
    page.draw_line((72, 290), (546, 290), width=1)
    page.insert_text((90, 310), "Layer      Component      Role")
    page.insert_text((90, 340), "Agent      Local model     Reasoning")
    page.draw_line((72, 370), (546, 370), width=1)
    document.save(pdf_path)
    document.close()

    document = fitz.open(pdf_path)
    page = document[0]
    lines = _page_text_lines(page)
    first = next(index for index, item in enumerate(lines) if item.text.startswith("Table 1"))
    second = next(index for index, item in enumerate(lines) if item.text.startswith("Table 2"))
    _, first_caption_rect = _caption_text_and_rect(lines, first, page, "table")
    _, second_caption_rect = _caption_text_and_rect(lines, second, page, "table")
    first_rect, _ = _border_enclosed_table_rect_for_caption(page, first_caption_rect)
    second_rect, _ = _border_enclosed_table_rect_for_caption(page, second_caption_rect)
    document.close()

    assert first_rect is not None and first_rect.y0 < 120 and first_rect.y1 >= 205
    assert second_rect is not None and second_rect.y0 <= 290 and second_rect.y1 >= 365


def test_caption_below_table_uses_nearest_rule_pair_after_intervening_prose(tmp_path):
    pdf_path = tmp_path / "stacked-caption-below.pdf"
    document = fitz.open()
    page = document.new_page(width=612, height=792)
    # An earlier table and a prose/heading block share the same column.
    for y in (110, 140, 210):
        page.draw_line((319.5, y), (558, y), width=1)
    page.insert_text((330, 130), "Method   Score")
    page.insert_text((330, 180), "Old     0.4")
    page.insert_text((330, 245), "The retrieval procedure uses a separate case library.")
    page.insert_text((330, 270), "Text-to-CAD Generation")
    # The target table is below the prose and its caption is below the body.
    for y in (320, 336, 386):
        page.draw_line((319.5, y), (558, y), width=1)
    page.insert_text((330, 334), "Method   IoU   Success")
    page.insert_text((330, 360), "CADIR   0.30  1.00")
    page.insert_text((360, 408), "Table 4: Text-to-CAD generation results.")
    document.save(pdf_path)
    document.close()

    document = fitz.open(pdf_path)
    page = document[0]
    lines = _page_text_lines(page)
    caption_index = next(index for index, item in enumerate(lines) if item.text.startswith("Table 4"))
    _, caption_rect = _caption_text_and_rect(lines, caption_index, page, "table")
    table_rect, table_text = _border_enclosed_table_rect_for_caption(page, caption_rect)
    document.close()

    assert table_rect is not None
    assert table_rect.y0 >= 320
    assert table_rect.y1 <= 386
    assert "CADIR" in table_text
    assert "retrieval procedure" not in table_text


def test_failed_replaceable_key_asset_is_quarantined_instead_of_blocking_report(tmp_path):
    bad_path = tmp_path / "bad-table.png"
    good_path = tmp_path / "good-table.png"
    Image.new("RGB", (1200, 180), "white").save(bad_path)
    Image.new("RGB", (1200, 600), "white").save(good_path)
    assets = [
        PaperAsset("table", 1, bad_path, "Table 1. Positioning", "Method Score"),
        PaperAsset("table", 2, good_path, "Table 3. Main results", "Method Score Cost\nBase 1 2\nOurs 3 4", rect=fitz.Rect(10, 10, 500, 250)),
    ]
    context = PaperWorkflowContext(
        input_path="paper.pdf",
        output_dir=tmp_path,
        pages=None,
        summary_language="中文",
        codex_envs={},
        max_assets=2,
        summary=(
            "## 关键结果\n如表1所示，论文给出比较定位。\n[[ASSET:1]]\n"
            "主实验结果见表3。\n[[ASSET:2]]"
        ),
        assets=assets,
    )
    context.verification = VerificationResult(
        passed=False,
        errors=["Visual Asset Guard: asset 1 table crop appears to contain only caption/header"],
        hard_failures=[{
            "type": "table_body_missing",
            "asset_id": 1,
            "reason_code": "table_body_missing",
            "reason": "Visual Asset Guard: asset 1 table crop appears to contain only caption/header",
        }],
        findings=[Finding.create(
            stage="local_guard",
            severity="error",
            confidence=0.98,
            asset_id=1,
            reason_code="table_body_missing",
            human_message="asset 1 table crop appears to contain only caption/header",
            provenance=("local:visual-heuristic",),
        )],
    )
    context.guard_results = [GuardResult(
        name="Visual Asset Guard",
        status="failed",
        errors=list(context.verification.errors),
        findings=list(context.verification.findings),
    )]

    quarantined = _quarantine_recoverable_visual_failures(context)

    assert quarantined == {1}
    assert "[[ASSET:1]]" not in context.summary
    assert "表1" not in context.summary
    assert not context.verification.hard_failures
    assert context.verification.soft_warnings
    assert context.guard_results[0].status == "warning"


def test_table_caption_below_body_recovers_table_without_neighboring_figure():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(342, 276, 520, 277)},
                {"rect": fitz.Rect(342, 350, 520, 351)},
            ]

    lines = [
        line("0.8", 310, 286, 326, 296),
        line("Method Score Cost", 344, 282, 500, 293),
        line("Teacher 84.2 1.0", 344, 304, 490, 315),
        line("GTR-Turbo 86.7 0.4", 344, 326, 505, 337),
        line("Table 2: Main comparison of agent performance.", 365, 364, 520, 376),
    ]

    caption_text, caption_rect = _caption_text_and_rect(lines, 4, FakePage(), "table")
    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, lines)

    assert caption_text.startswith("Table 2")
    assert table_rect is not None
    assert table_rect.x0 >= 337
    assert "GTR-Turbo" in table_text
    assert "0.8" not in table_text


def test_side_by_side_figure_and_table_captions_stay_in_their_columns():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    lines = [
        line("Figure 4. Training curves on Points24. While GTR benefits", 58, 374.8, 355.5, 383.7),
        line("the Points24 task. GTR-Turbo significantly outperforms", 365, 385.6, 555, 394.7),
        line("from external knowledge in the early stage, GTR-Turbo", 58, 385.8, 355.5, 394.7),
        line("maintains a rational reasoning process throughout training.", 58, 396.6, 355.5, 405.7),
        line("other methods in success rate and episode return.", 365, 396.6, 553, 405.7),
    ]

    figure_caption, figure_rect = _caption_text_and_rect(lines, 0, FakePage(), "figure")

    assert "external knowledge" in figure_caption
    assert "GTR-Turbo significantly" not in figure_caption
    assert "success rate and episode return" not in figure_caption
    assert figure_rect.x1 <= 361


def test_split_full_width_table_caption_is_reconstructed_before_cropping():
    class FakeTable:
        bbox = (64, 106, 552, 335)

        def extract(self):
            return [["Method", "MATH", "GSM8K"], ["RAAS", "60.87", "95.16"]]

    class FakeTables:
        tables = [FakeTable()]

    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def find_tables(self):
            return FakeTables()

    lines = [
        line("Main results across agentic systems. Accuracy (%) on benchmarks.", 99, 72.8, 553, 81.8),
        line("Table 1.", 58, 72.9, 88, 81.8),
        line("underlined.", 58, 83.8, 99, 92.8),
    ]

    caption_text, caption_rect = _caption_text_and_rect(lines, 1, FakePage(), "table")
    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, lines)

    assert caption_text.startswith("Table 1. Main results")
    assert caption_rect.x1 >= 553
    assert table_rect == fitz.Rect(64, 106, 552, 335)
    assert "RAAS" in table_text


def test_table_below_caption_uses_merged_detector_fragments_above_not_formula_below():
    class FakeTable:
        def __init__(self, bbox, rows):
            self.bbox = bbox
            self._rows = rows

        def extract(self):
            return self._rows

    class FakeTables:
        tables = [
            FakeTable((64, 350, 293, 418), [["Method", "Level 1"], ["GPT-4", "9.85"]]),
            FakeTable((64, 421, 293, 495), [["AutoAgents", "16.67"], ["RAAS", "29.53"]]),
        ]

    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def find_tables(self):
            return FakeTables()

    caption_rect = fitz.Rect(58, 508, 295, 528)

    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, [])

    assert table_rect == fitz.Rect(64, 350, 293, 495)
    assert "GPT-4" in table_text
    assert "RAAS" in table_text


def test_table_crop_keeps_title_case_group_labels_and_following_rows():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def find_tables(self):
            raise RuntimeError("detector unavailable")

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(72, 121, 279, 121)},
                {"rect": fitz.Rect(72, 137, 279, 137)},
                {"rect": fitz.Rect(72, 183, 279, 183)},
                {"rect": fitz.Rect(72, 209, 279, 209)},
            ]

    lines = [
        line("Table 2. Generalizability to other domains.", 58, 73, 295, 82),
        line("Domain", 72, 126, 100, 134),
        line("Benchmark", 148, 126, 188, 134),
        line("Base", 205, 126, 221, 134),
        line("Ours", 233, 126, 250, 134),
        line("Gain", 262, 126, 279, 134),
        line("ChartQA", 148, 141, 177, 149),
        line("87.3", 206, 141, 220, 149),
        line("91.2", 234, 141, 249, 149),
        line("+3.9", 263, 141, 278, 149),
        line("Chart Reasoning", 72, 156, 126, 164),
        line("ChartQAPro", 148, 162, 188, 170),
        line("41.3", 206, 162, 220, 170),
        line("46.3", 234, 162, 249, 170),
        line("+5.0", 263, 162, 278, 170),
        line("Design2Code", 148, 188, 191, 196),
        line("29.1", 206, 188, 220, 196),
        line("34.3", 234, 188, 249, 196),
        line("+5.2", 263, 188, 278, 196),
        line("Multimodal Coding", 72, 193, 136, 201),
        line("UIFlow2Code", 148, 198, 193, 206),
        line("75.9", 206, 198, 220, 206),
        line("81.5", 234, 198, 249, 206),
        line("+5.6", 263, 198, 278, 206),
        line("Table 3. Next table.", 58, 214, 295, 223),
    ]

    caption_text, caption_rect = _caption_text_and_rect(lines, 0, FakePage(), "table")
    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, lines)

    assert caption_text.startswith("Table 2")
    assert table_rect is not None
    assert table_rect.y1 >= 209
    assert "ChartQAPro" in table_text
    assert "UIFlow2Code" in table_text


def test_adaptive_recapture_expands_truncated_table_to_lower_border():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(72, 121, 279, 121)},
                {"rect": fitz.Rect(72, 137, 279, 137)},
                {"rect": fitz.Rect(72, 183, 279, 183)},
                {"rect": fitz.Rect(72, 209, 279, 209)},
            ]

        def get_textbox(self, rect):
            return "Domain Benchmark Base Ours Gain\nChartQA 87.3 91.2 +3.9\nUIFlow2Code 75.9 81.5 +5.6"

    original = PaperAsset(
        "table",
        8,
        Path("table2.png"),
        "Table 2. Generalizability.",
        text="Domain Benchmark Base Ours Gain\nChartQA 87.3 91.2 +3.9",
        rect=fitz.Rect(72, 121, 279, 154),
    )
    lines = [
        line("Table 2. Generalizability.", 58, 73, 295, 82),
        line("Chart Reasoning", 72, 156, 126, 164),
        line("Table 3. Next table.", 58, 214, 295, 223),
    ]

    with TemporaryDirectory() as temp_dir, patch(
        "paper_agent.paper_summary._page_text_lines",
        return_value=lines,
    ), patch("paper_agent.paper_summary._save_clip"):
        replacement = _adaptive_visual_recapture(
            FakePage(),
            original,
            Path(temp_dir),
            7,
            ["Visual Asset Guard: asset 7 truncated_table"],
        )

    assert replacement is not None
    assert replacement.rect is not None
    assert replacement.rect.y1 >= 209
    assert replacement.path.name == "asset-07-expanded-table.png"


def test_table_crop_stops_before_unnumbered_section_heading():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

        def get_drawings(self):
            return [
                {"rect": fitz.Rect(40, 470, 610, 471)},
                {"rect": fitz.Rect(40, 586, 610, 587)},
            ]

    lines = [
        line("Table 3: Quantitative comparison on the real-world dataset.", 184, 433, 431, 444),
        line("Method", 42, 456, 100, 468),
        line("PSNR", 140, 456, 180, 468),
        line("SSIM", 215, 456, 255, 468),
        line("LPIPS", 280, 456, 330, 468),
        line("MANIQA", 360, 456, 420, 468),
        line("CLIP-IQA", 455, 456, 525, 468),
        line("MUSIQ", 555, 456, 610, 468),
        line("AirNet [28]", 42, 480, 120, 490),
        line("23.3067", 140, 480, 190, 490),
        line("0.7471", 215, 480, 260, 490),
        line("0.4484", 280, 480, 330, 490),
        line("0.2356", 360, 480, 410, 490),
        line("0.3272", 455, 480, 505, 490),
        line("35.2690", 555, 480, 610, 490),
        line("PromptIR [37]", 42, 500, 120, 510),
        line("23.8647", 140, 500, 190, 510),
        line("0.7542", 215, 500, 260, 510),
        line("0.4341", 280, 500, 330, 510),
        line("0.2405", 360, 500, 410, 510),
        line("0.3270", 455, 500, 505, 510),
        line("35.4811", 555, 500, 610, 510),
        line("4KAgent [66]", 42, 540, 120, 550),
        line("23.6295", 140, 540, 190, 550),
        line("0.7242", 215, 540, 260, 550),
        line("0.3569", 280, 540, 330, 550),
        line("0.3200", 360, 540, 410, 550),
        line("0.4513", 455, 540, 505, 550),
        line("54.4647", 555, 540, 610, 550),
        line("SEAR", 42, 560, 85, 570),
        line("24.4078", 140, 560, 190, 570),
        line("0.7425", 215, 560, 260, 570),
        line("0.3371", 280, 560, 330, 570),
        line("0.3174", 360, 560, 410, 570),
        line("0.4519", 455, 560, 505, 570),
        line("54.6686", 555, 560, 610, 570),
        line("Real-World Generalization", 161, 598, 295, 608),
        line("Evaluation on the real-world dataset demonstrates robustness.", 135, 619, 481, 629),
    ]

    caption_text, caption_rect = _caption_text_and_rect(lines, 0, FakePage(), "table")
    table_rect, table_text = _table_rect_for_caption(FakePage(), caption_rect, lines)

    assert "Real-World Generalization" not in table_text
    assert table_rect is not None
    assert table_rect.y1 < 598


def test_captioned_assets_win_over_generic_table_covering_figure_and_table():
    assets = [
        PaperAsset("table", 12, Path("page-012-captioned-table-01.png"), "Table 4.", rect=fitz.Rect(138, 370, 478, 452)),
        PaperAsset("figure", 12, Path("page-012-captioned-figure-01.png"), "Fig. 5.", rect=fitz.Rect(37, 267, 575, 347)),
        PaperAsset("table", 12, Path("page-012-table-01.png"), "Table 4.", rect=fitz.Rect(35, 260, 580, 704)),
    ]

    result = _deduplicate_assets(assets)

    assert [asset.path.name for asset in result] == [
        "page-012-captioned-table-01.png",
        "page-012-captioned-figure-01.png",
    ]


def test_visual_asset_guard_blocks_model_detected_mixed_crop():
    class FakeMessage:
        content = (
            '{"passed": false, "issues": ['
            '{"severity": "error", "type": "mixed_figure_table", "reason": "table screenshot also contains a separate figure"}'
            "]}"
        )

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        def create(self, **_request):
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    with TemporaryDirectory() as tmp:
        image_path = Path(tmp) / "bad-table.png"
        Image.new("RGB", (640, 360), "white").save(image_path)
        assets = [PaperAsset("table", 1, image_path, "Table 4. Quantitative comparison")]
        result = _visual_asset_guard("[[ASSET:1]]", assets, FakeClient(), "vision-test-model")

    assert result.status == "failed"
    assert any("mixed_figure_table" in error for error in result.errors)


def test_parse_visual_asset_guard_response_normalizes_bad_json_as_warning():
    result = _parse_visual_asset_guard_response("not json")

    assert result["issues"][0]["severity"] == "warning"
    assert result["issues"][0]["type"] == "invalid_visual_guard_json"


def test_completion_content_accepts_openai_compatible_response_shapes():
    assert _completion_content("direct text") == "direct text"
    assert _completion_content({"choices": [{"message": {"content": "dict text"}}]}) == "dict text"
    assert _completion_content({"output_text": "responses text"}) == "responses text"


def test_completion_content_rejects_sse_control_frames_as_model_text():
    control_only = (
        'data: {"id":"","choices":[],"usage":{"output_tokens":0}}\n\n'
        "data: [DONE]"
    )
    streamed_text = (
        'data: {"choices":[{"delta":{"content":"中文"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"报告"}}]}\n\n'
        "data: [DONE]"
    )

    assert _completion_content(control_only) == ""
    assert _completion_content(streamed_text) == "中文报告"


def test_final_draft_contract_rejects_partial_and_transport_payloads():
    assert any(
        "SSE" in error
        for error in _report_draft_contract_errors('data: {"choices":[]}\ndata: [DONE]')
    )
    errors = _report_draft_contract_errors(
        "# Test\n\n## 方法主线\n局部方法。\n\n## 关键结果\n局部结果。"
    )
    assert any("缺少必需章节" in error for error in errors)
    assert _report_draft_contract_errors(_valid_test_summary()) == []


def test_asset_only_recheck_reuses_prior_claim_verification():
    prior = VerificationResult(
        False,
        hard_failures=[
            {
                "type": "guard_failure",
                "claim": "",
                "reason": "Visual Asset Guard: asset 5 needs recapture",
            }
        ],
        soft_warnings=[
            {"type": "weak_evidence", "claim": "结论", "reason": "证据范围有限"}
        ],
        findings=[
            Finding.create(
                stage="visual_guard",
                severity="error",
                confidence=0.95,
                reason_code="table_truncated",
                human_message="asset 5 needs recapture",
                asset_id=5,
                provenance=("vision_model",),
            ),
            Finding.create(
                stage="verifier",
                severity="warning",
                confidence=0.7,
                reason_code="weak_evidence",
                human_message="evidence is narrow",
                provenance=("verifier",),
            ),
        ],
    )

    reused = _verification_for_targeted_guard_recheck(
        prior,
        {"Asset Guard", "Visual Asset Guard"},
    )

    assert reused is not None
    assert reused.passed
    assert reused.hard_failures == []
    assert reused.soft_warnings == prior.soft_warnings
    assert all(finding.asset_id is None for finding in reused.findings)


def test_report_compiler_keeps_existing_table_marker_beside_its_reference():
    summary = """# VPR-Evolve

## 方法主线
### 数据与任务定义
表1给出了训练数据、评测任务与资源边界。

## 关键结果
如图2所示，方法在持续演化过程中取得稳定改进。
[[ASSET:3]]
表3汇总了主要基准上的结果对比。
[[ASSET:4]]

## 总结
实验结果支持论文的主要结论。
"""
    assets = [
        PaperAsset("figure", 1, Path("figure1.png"), "Figure 1. Overview."),
        PaperAsset("table", 2, Path("table1.png"), "Table 1. Data and task setup."),
        PaperAsset("figure", 3, Path("figure2.png"), "Figure 2. Evolution process."),
        PaperAsset("table", 4, Path("table3.png"), "Table 3. Benchmark results."),
    ]

    compiled = _compile_report_asset_references(summary, assets)

    method_body = _section_body(compiled, "方法主线")
    result_body = _section_body(compiled, "关键结果")
    assert "表1给出了" in method_body
    assert "[[ASSET:2]]" in method_body
    assert "[[ASSET:2]]" not in result_body
    assert "[[ASSET:3]]" in result_body
    assert "[[ASSET:4]]" in result_body
    assert _asset_guard(compiled, assets).status == "passed"


def test_formula_column_bounds_allow_cross_column_equation_overhang():
    class FakePage:
        rect = fitz.Rect(0, 0, 612, 792)

    left, right = _formula_column_bounds(FakePage(), fitz.Rect(408, 207, 461, 219))

    assert left < 318
    assert right > 575

