import hashlib
import html
import io
import os
import altair as alt
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, 'models')
BIN_MIN = 5          # minutes per trend bin
BATCH = 16
MAX_CLIPS = 2000     # one episode is about 150 clips
MAX_CHARS = 2000     # longer text is cut before tokenizing

# Emotion colours: validated for colour-blind separation on the dark surface, no blue.
EMO_COLORS = {'sarcastic': '#B5689D', 'happy': '#DD7B2B', 'surprise': '#00B0A2', 'contempt': '#6C7E1E',
              'sad': '#AE7EE2', 'hopeful': '#45B164', 'excited': '#8959BA', 'anger': '#D87972'}
OTHER = ['sympathetic', 'disgust', 'fear']   # rarest emotions share one line in the trend chart
OTHER_LABEL = 'other (sympathetic, disgust, fear)'
OTHER_COLOR = '#9A948A'
NEUTRAL_COLOR = '#4A4844'
ORDER = list(EMO_COLORS) + OTHER + ['neutral']


# The models in the dropdown, best first. Each run has its own file in the models folder.
CATALOG = [
    {'key': 'plain', 'file': 'plain.pt', 'label': 'Plain text model, trained for the app',
     'note': 'Looks at the text of each clip only. Test macro-F1 for 12 emotions is about 0.205 in the notebook (average of 3 seeds).'},
    {'key': 'run3', 'file': 'run3.pt', 'label': 'Run 3, final run',
     'note': 'Also looks at the 2 clips before and after each clip. Test macro-F1 for 12 emotions: 0.202. Run 3 gave exactly the same model as run 2, '
             'because the seeds are fixed.'},
    {'key': 'run2', 'file': 'run2.pt', 'label': 'Run 2, fixed design',
     'note': 'Also looks at the 2 clips before and after each clip. Learning rate 0.0003, dropout 0.5, label smoothing. Test macro-F1 for 12 emotions: 0.202.'},
    {'key': 'run1', 'file': 'run1.pt', 'label': 'Run 1, first design',
     'note': 'Looks at the text of each clip only. Learning rate 0.001, dropout 0.3, and it stopped learning after 1 epoch. Test macro-F1 for 12 emotions: 0.197.'},
]
AVAILABLE = [m for m in CATALOG if os.path.exists(os.path.join(MODELS_DIR, m['file']))]


def color_of(emotion):
    if emotion == 'neutral':
        return NEUTRAL_COLOR
    return EMO_COLORS.get(emotion, OTHER_COLOR)


st.set_page_config(page_title='Podcast Emotion', layout='wide')
with open(os.path.join(HERE, 'style.css'), encoding='utf-8') as f:
    st.markdown('<style>' + f.read() + '</style>', unsafe_allow_html=True)


@st.cache_resource   # each model file is loaded once per server
def load_head(file):
    ckpt = torch.load(os.path.join(MODELS_DIR, file), map_location='cpu', weights_only=True)
    n_in = ckpt['state_dict']['0.weight'].shape[1]
    mlp = nn.Sequential(nn.Linear(n_in, ckpt['hidden']), nn.GELU(), nn.Dropout(0.5), nn.Linear(ckpt['hidden'], len(ckpt['classes'])))
    mlp.load_state_dict(ckpt['state_dict'])
    mlp.eval()
    return ckpt, mlp, n_in == 2 * len(ckpt['mu'])   # a model with twice the inputs also reads the clips around


@st.cache_resource
def load_encoder(name):
    return AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()


def embed(texts, ckpt, bar):
    tok, encoder = load_encoder(ckpt['encoder'])
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths together, less padding
    out = torch.zeros(len(texts), encoder.config.hidden_size)
    with torch.inference_mode():
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            batch = tok([ckpt['prefix'] + texts[i] for i in idx], padding=True, truncation=True,
                        max_length=ckpt['max_len'], return_tensors='pt')
            hidden = encoder(**batch).last_hidden_state
            if ckpt['pooling'] == 'mean':
                mask = batch['attention_mask'].unsqueeze(-1).float()
                out[idx] = (hidden * mask).sum(1) / mask.sum(1)
            else:
                out[idx] = hidden[:, 0]
            bar.progress(min(start + BATCH, len(order)) / len(order), text='Reading clips')
    return out


def add_context(x, k=2):
    # the same idea as in train.ipynb: next to each clip, the average of the k clips before and after it
    n = len(x)
    ctx = torch.zeros_like(x)
    for i in range(n):
        near = [j for j in range(max(0, i - k), min(n, i + k + 1)) if j != i]
        ctx[i] = x[near].mean(0) if near else x[i]
    return torch.cat([x, ctx], dim=1)


def classify(emb, ckpt, mlp, uses_context):
    x = (emb - ckpt['mu']) / ckpt['sd']
    if uses_context:
        x = add_context(x)
    with torch.inference_mode():
        prob = torch.softmax(mlp(x), dim=1)
    top, pred = prob.max(1)
    return [ckpt['classes'][i] for i in pred.tolist()], [round(v, 3) for v in top.tolist()]


def clock(seconds):
    return '%d:%02d' % (seconds // 60, seconds % 60)


def stat(label, value):
    return '<div class="pe-stat"><div class="pe-stat-label">' + label + '</div><div class="pe-stat-value">' + value + '</div></div>'


def chart_style(chart):
    chart = chart.properties(padding={'left': 24, 'right': 12, 'top': 8, 'bottom': 8})   # axis labels stay inside on phones
    return (chart.configure(background='#19191b').configure_view(stroke=None)
            .configure_axis(gridColor='#2a2a2c', domainColor='#2a2a2c', tickColor='#2a2a2c', labelColor='#85858b',
                            titleColor='#85858b', labelFont='IBM Plex Mono', titleFont='IBM Plex Sans', labelFontSize=11)
            .configure_legend(labelColor='#a1a1a6', titleColor='#85858b', labelFont='IBM Plex Sans', labelFontSize=12,
                              orient='bottom', symbolType='stroke'))


st.markdown('<h1 class="pe-title">Podcast Emotion</h1>'
            '<p class="pe-sub">Upload a transcribed Urdu podcast episode and see the emotion of every clip.</p>',
            unsafe_allow_html=True)

if not AVAILABLE:
    st.error('No model file found. Put the model files in the models folder next to app.py.')
    st.stop()
choice = st.selectbox('Model', AVAILABLE, format_func=lambda m: m['label'])
st.markdown('<p class="pe-note">' + html.escape(choice['note']) + '</p>', unsafe_allow_html=True)

file = st.file_uploader('Episode CSV', type='csv', label_visibility='collapsed')
if file is None:
    st.markdown('<div class="pe-empty">No episode yet. The CSV needs one row per clip, with the columns '
                '<span class="pe-mono">start_s</span> (clip start in seconds) and '
                '<span class="pe-mono">transcript</span> (the Urdu text).</div>', unsafe_allow_html=True)
    st.stop()

raw = file.getvalue()
try:
    df = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig')
except Exception:
    st.error('This file could not be read as a CSV.')
    st.stop()
df.columns = [str(c).strip() for c in df.columns]

if 'transcript' not in df.columns and 'human_transcript' in df.columns:
    df = df.rename(columns={'human_transcript': 'transcript'})

missing = [c for c in ['start_s', 'transcript'] if c not in df.columns]
if missing:
    st.error('The CSV is missing the column' + ('s ' if len(missing) > 1 else ' ') + ', '.join(missing) + '.')
    st.stop()
df['start_s'] = pd.to_numeric(df['start_s'], errors='coerce')
valid = df.start_s.between(0, 1e6)   # a number of seconds; also drops empty, negative and infinite values
bad = int((~valid).sum())
df = df[valid].sort_values('start_s').reset_index(drop=True)
df['transcript'] = df['transcript'].fillna('').astype(str)
if df.empty:
    st.error('No rows have a valid start_s value (seconds from the start of the episode).')
    st.stop()
if len(df) > MAX_CLIPS:
    st.error('This file has %d clips. The limit is %d, which is far more than one episode.' % (len(df), MAX_CLIPS))
    st.stop()
if bad:
    st.warning('%d rows without a valid start_s were skipped.' % bad)

try:
    ckpt, mlp, uses_context = load_head(choice['file'])
except Exception:
    st.error('This model file could not be loaded. Use a plain or context model file made by train.ipynb or train_app_model.ipynb.')
    st.stop()
texts = [' '.join(t.split())[:MAX_CHARS] for t in df.transcript]
emb_key = (hashlib.sha256(raw).hexdigest(), ckpt['encoder'], ckpt['pooling'], ckpt['prefix'], ckpt['max_len'])
if st.session_state.get('emb_key') != emb_key:   # read the text once per file, switching models then takes a moment
    with st.spinner('Loading the language model'):
        load_encoder(ckpt['encoder'])
    bar = st.progress(0.0, text='Reading clips')
    st.session_state['emb'] = embed(texts, ckpt, bar)
    st.session_state['emb_key'] = emb_key
    bar.empty()
df['emotion'], df['confidence'] = classify(st.session_state['emb'], ckpt, mlp, uses_context)
df['model'] = choice['label']

minutes = df.start_s / 60
non_neutral = df[df.emotion != 'neutral']
top_emotion = non_neutral.emotion.value_counts().index[0] if len(non_neutral) else '-'
st.markdown('<div class="pe-stats">' + stat('Clips', '%d' % len(df)) + stat('Length, min', '%.0f' % minutes.max())
            + stat('Non-neutral clips', '%.0f%%' % (100 * len(non_neutral) / len(df))) + stat('Most common emotion', top_emotion)
            + '</div>', unsafe_allow_html=True)

ticks = ''.join('<div class="pe-tick" style="background:%s" title="%s %s"></div>' % (color_of(e), clock(int(s)), e)
                for s, e in zip(df.start_s, df.emotion))
st.markdown('<div class="pe-strip" role="img" aria-label="One tick per clip, coloured by predicted emotion">' + ticks + '</div>',
            unsafe_allow_html=True)
legend = ''.join('<span><span class="pe-dot" style="background:%s"></span>%s</span>' % (c, e) for e, c in EMO_COLORS.items())
legend += '<span><span class="pe-dot" style="background:%s"></span>%s</span>' % (OTHER_COLOR, 'sympathetic, disgust, fear')
legend += '<span><span class="pe-dot" style="background:%s"></span>neutral</span>' % NEUTRAL_COLOR
st.markdown('<div class="pe-legend">' + legend + '</div>', unsafe_allow_html=True)

# emotion share per 5-minute bin
df['bin'] = (minutes // BIN_MIN * BIN_MIN).astype(int)
share = pd.crosstab(df.bin, df.emotion, normalize='index').reindex(columns=ORDER, fill_value=0) * 100
series = share[list(EMO_COLORS)].copy()
series[OTHER_LABEL] = share[OTHER].sum(axis=1)
default = list(series.mean().sort_values(ascending=False).index[:4])
st.markdown('<h2 class="pe-h">Emotion share over time</h2>', unsafe_allow_html=True)
chosen = st.multiselect('Emotions shown', list(series.columns), default=default, max_selections=6)
if chosen:
    tidy = series[chosen].reset_index().melt('bin', var_name='emotion', value_name='share')
    scale = alt.Scale(domain=chosen, range=[OTHER_COLOR if e == OTHER_LABEL else EMO_COLORS[e] for e in chosen])
    base = alt.Chart(tidy).encode(
        x=alt.X('bin:Q', title='Minute', axis=alt.Axis(tickMinStep=BIN_MIN)),
        y=alt.Y('share:Q', title='Share of clips, %', scale=alt.Scale(domainMin=0)),
        color=alt.Color('emotion:N', scale=scale, legend=alt.Legend(title=None)),
        strokeDash=alt.condition(alt.datum.emotion == OTHER_LABEL, alt.value([4, 3]), alt.value([1, 0])))
    lines = base.mark_line(strokeWidth=2, interpolate='monotone')
    dots = base.mark_circle(size=48, opacity=1).encode(
        tooltip=[alt.Tooltip('emotion:N'), alt.Tooltip('bin:Q', title='Minute'), alt.Tooltip('share:Q', title='Share %', format='.1f')])
    st.altair_chart(chart_style((lines + dots).properties(height=320)), theme=None, width='stretch')
else:
    st.info('Pick at least one emotion to draw.')
with st.expander('Share table, all 12 emotions'):
    table = share.round(1)
    table.index = ['%d-%d min' % (b, b + BIN_MIN) for b in table.index]
    st.dataframe(table, width='stretch')

# one tick per clip, one row per emotion
st.markdown('<h2 class="pe-h">Clip timeline</h2>', unsafe_allow_html=True)
rows = [e for e in ORDER if e in set(df.emotion)]
timeline = alt.Chart(df[['emotion', 'confidence']].assign(minute=minutes)).mark_tick(thickness=3, height=18).encode(
    x=alt.X('minute:Q', title='Minute', axis=alt.Axis(tickMinStep=BIN_MIN)),
    y=alt.Y('emotion:N', sort=rows, title=None),
    color=alt.Color('emotion:N', scale=alt.Scale(domain=ORDER, range=[color_of(e) for e in ORDER]), legend=None),
    tooltip=[alt.Tooltip('minute:Q', title='Minute', format='.1f'), 'emotion:N', alt.Tooltip('confidence:Q', format='.2f')])
st.altair_chart(chart_style(timeline.properties(height=max(160, 40 * len(rows)))), theme=None, width='stretch')

# clip table: every cell is escaped, uploaded text is never rendered as HTML
st.markdown('<h2 class="pe-h">Predictions</h2>', unsafe_allow_html=True)
shown = df.head(300)
body = ''.join(
    '<tr><td class="num">%d</td><td class="num">%s</td><td><span class="pe-dot" style="background:%s"></span>%s</td>'
    '<td class="num">%.0f%%</td><td class="urdu">%s</td></tr>'
    % (i + 1, clock(int(r.start_s)), color_of(r.emotion), html.escape(r.emotion), 100 * r.confidence, html.escape(' '.join(r.transcript.split())[:400]))
    for i, r in enumerate(shown.itertuples()))
st.markdown('<div class="pe-table-wrap"><table class="pe-table"><thead><tr><th>#</th><th>Start</th><th>Emotion</th>'
            '<th>Confidence</th><th>Transcript</th></tr></thead><tbody>' + body + '</tbody></table></div>', unsafe_allow_html=True)
if len(df) > len(shown):
    st.markdown('<p class="pe-cap">Showing the first %d of %d clips. The download has all of them.</p>' % (len(shown), len(df)),
                unsafe_allow_html=True)
out = df.drop(columns=['bin'], errors='ignore')
st.download_button('Download predictions', out.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv', 'text/csv')
