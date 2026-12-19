"""Turn a prediction + its SHAP explanation into advice an academic advisor can act on.

Uses Claude (Anthropic API) when credentials are available (ANTHROPIC_API_KEY or `ant auth login`);
otherwise falls back to simple rules so the app still works offline.
Set ADVISOR_LLM=off to always use rules. ADVISOR_MODEL overrides the model.

The LLM only RE-WORDS facts we give it (probability, top factors, recent history); it never sees
the raw dataset and is told not to invent numbers.
"""
import os
import json

DEFAULT_MODEL = os.environ.get('ADVISOR_MODEL', 'claude-opus-5-5')

SYSTEM_PROMPT = """Bạn là trợ lý cho cố vấn học tập ở trường đại học.
Bạn nhận kết quả của một mô hình dự báo nguy cơ bị cảnh báo học tập ở giai đoạn/học kỳ tới của MỘT sinh viên:
xác suất, các yếu tố ảnh hưởng nhiều nhất (giá trị SHAP: dương = làm tăng nguy cơ, âm = làm giảm) và lịch sử gần đây.

Viết bằng tiếng Việt, ngắn gọn, gồm đúng 3 phần với tiêu đề in đậm:
**Tóm tắt** - 1-2 câu về mức nguy cơ.
**Vì sao** - tối đa 3 gạch đầu dòng, diễn giải các yếu tố bằng ngôn ngữ đời thường.
**Gợi ý hành động** - 2-4 gạch đầu dòng cụ thể cho cố vấn (liên hệ, hỗ trợ, theo dõi gì).

Quy tắc: chỉ dùng số liệu được cung cấp, không bịa thêm; đây là xác suất của mô hình chứ không phải kết luận,
không dán nhãn hay phán xét sinh viên; không đề cập tới giới tính, khuyết tật, vùng miền như một nguyên nhân."""


def _facts(student_id, proba, level, factors, history=None):
    return {
        'ma_sinh_vien': str(student_id),
        'xac_suat_bi_canh_bao_ky_toi': round(float(proba), 3),
        'muc_nguy_co': level,
        'yeu_to_anh_huong': factors,
        'lich_su_gan_day': history or [],
    }


def advise_rules(student_id, proba, level, factors, history=None):
    """Offline fallback: template advice from the top risk-increasing factors."""
    ups = [f for f in factors if f['impact'] > 0][:3]
    tips = []
    text = ' '.join(f['feature'].lower() for f in ups)
    if 'click' in text or 'ngày hoạt động' in text:
        tips.append('Liên hệ sớm để hỏi lý do ít tham gia học trực tuyến; nhắc lịch học/hệ thống LMS.')
    if 'bỏ nộp' in text or 'trễ' in text or 'tín chỉ rớt' in text or 'môn rớt' in text:
        tips.append('Rà soát các bài/môn còn thiếu, thống nhất kế hoạch nộp bù hoặc học lại.')
    if 'điểm' in text:
        tips.append('Giới thiệu nhóm học tập, giờ hỗ trợ của giảng viên hoặc trợ giảng.')
    if 'cảnh báo' in text:
        tips.append('Sinh viên đã có cảnh báo gần đây: đặt lịch gặp định kỳ 2 tuần/lần.')
    if not tips:
        tips.append('Theo dõi kết quả giai đoạn tới, chưa cần can thiệp đặc biệt.')
    why = '\n'.join(f"- {f['feature']} = {f['value']} (làm tăng nguy cơ)" for f in ups) or '- Không có yếu tố nổi bật làm tăng nguy cơ.'
    return (f"**Tóm tắt**\n\nSinh viên {student_id}: xác suất bị cảnh báo kỳ tới {proba:.0%} ({level}).\n\n"
            f"**Vì sao**\n\n{why}\n\n**Gợi ý hành động**\n\n" + '\n'.join(f'- {t}' for t in tips))


def advise_llm(student_id, proba, level, factors, history=None, model=DEFAULT_MODEL):
    import anthropic
    client = anthropic.Anthropic()
    facts = json.dumps(_facts(student_id, proba, level, factors, history), ensure_ascii=False, indent=1, default=str)
    resp = client.beta.messages.create(
        model=model,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={'effort': 'low'},  # short rewording task -> low effort keeps it fast and cheap
        # if a safety classifier declines, the API retries on a fallback model in the same call
        betas=['server-side-fallback-2026-07-01'],
        fallbacks='default',
        messages=[{'role': 'user', 'content': f'Dữ liệu dự báo:\n```json\n{facts}\n```'}],
    )
    if resp.stop_reason == 'refusal':
        raise RuntimeError('model declined the request')
    text = ''.join(b.text for b in resp.content if b.type == 'text').strip()
    if not text:
        raise RuntimeError(f'empty response (stop_reason={resp.stop_reason})')
    return text


def advise(student_id, proba, level, factors, history=None):
    """Return {'text': markdown advice, 'source': 'claude' | 'rules', 'note': optional error}."""
    if os.environ.get('ADVISOR_LLM', 'on').lower() != 'off':
        try:
            return {'text': advise_llm(student_id, proba, level, factors, history), 'source': 'claude'}
        except Exception as e:  # no credentials, network, rate limit... -> never break the app
            return {'text': advise_rules(student_id, proba, level, factors, history), 'source': 'rules',
                    'note': f'{type(e).__name__}: {str(e)[:200]}'}
    return {'text': advise_rules(student_id, proba, level, factors, history), 'source': 'rules'}
