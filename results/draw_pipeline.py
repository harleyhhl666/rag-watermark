import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# 创建画布
fig, ax = plt.subplots(figsize=(6, 10))
ax.axis('off')

# 画方框函数（无填充，文字更大）
def draw_box(text, x, y, width=3, height=0.8):
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02",
        linewidth=1.2,
        facecolor='white'  # 白色填充
    )
    ax.add_patch(box)
    ax.text(
        x + width/2,
        y + height/2,
        text,
        ha='center',
        va='center',
        fontsize=12  # 文字更大
    )

# 画箭头函数
def draw_arrow(x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", lw=1.2)
    )

# 位置参数
x = 1
y_positions = [
    9,   # Query
    8,   # Retriever
    7,   # Documents
    6,   # Key
    5,   # Generation
    4,   # Text
    3,   # Query reconstruction
    2,   # Retrieve
    1,   # Detection
    0    # Final
]

labels = [
    "Query",
    "Retriever\n(FAISS + Embedding)",
    "Top-k Documents",
    "Document Key\nDerivation",
    "LLM Generation\n+ KGW Watermark",
    "Generated Text",
    "Query Reconstruction",
    "Retrieve Candidate\nDocuments",
    "Watermark Detection\n(z-score)",
    "Final Detection\n(max z-score)"
]

# 画所有方框
for y, label in zip(y_positions, labels):
    draw_box(label, x, y)

# 画箭头
for i in range(len(y_positions)-1):
    draw_arrow(
        x + 1.5,
        y_positions[i],
        x + 1.5,
        y_positions[i+1] + 0.8
    )

# 设置画布范围
ax.set_xlim(0, 5)
ax.set_ylim(-1, 10)

# 保存图片
plt.savefig("rag_watermark_pipeline_nofill.png", dpi=300, bbox_inches='tight')
plt.show()