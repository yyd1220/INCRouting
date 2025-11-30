# INARouting 论文写作风格与指南

本文件旨在为AI助手提供明确的写作指导，以确保生成的论文内容在风格、术语和核心论点上保持一致性和准确性。

---

### **1. 核心术语与定义 (Key Terminology & Definitions)**

*   **聚合树 (Aggregation Tree)**: 一个从所有参与该Job的workers节点出发，汇聚到一个或多个聚合交换机，并最终指向该Job的PS节点的有向无环图。
*   **公平共享 (Fair Sharing)**: 当多个作业竞争同一网络资源（链路或交换机）时，该资源的容量在这些作业间平均分配的原则。
*   **作业完成时间 (Job Completion Time, JCT)**: 统一使用缩写JCT。
*   **(可补充其他术语)**

---

### **2. 写作风格与偏好 (Writing Style & Preferences)**

*   **人称**: 统一使用第一人称复数"我们 (we)"来指代作者。
*   **时态**: 
    *   描述我们的方法、模型时，使用现在时 (e.g., "Our model ensures...").
    *   描述实验结果、具体发现时，使用过去时 (e.g., "INARouting achieved...").
*   **偏好词汇**: (可根据您的偏好修改)
    *   倾向于使用 `demonstrate` 而不是 `show`.
    *   倾向于使用 `leverage` 或 `utilize` 而不是 `use`.
    *   倾向于使用 `significant` 而不是 `obvious`.
*   **缩写规范**: 所有技术术语的缩写在首次出现时必须提供全称，例如 `In-Network Aggregation (INA)`.

---

### **3. 关键主张与核心论点 (Key Claims & Core Arguments)**

*在此处列出您希望论文反复强调的核心观点，AI在组织论述时会优先突出这些内容。*

1.  **论点一**: INARouting是第一个在多作业(multi-job)场景下，以资源**公平共享**为原则来联合优化聚合点和路由路径的算法模型。
2.  **论点二**: 我们的松弛-启发式算法(`INARouting-Relax`)，能够在性能损失极小（例如，与最优解差距小于5%）的前提下，将求解时间缩短数个数量级，使其具备现实可用性。
3.  **论点三**: 与现有SOTA算法相比，INARouting不仅提升了网络总吞吐量，更通过其公平性设计，显著改善了长尾作业的完成时间，提升了整体作业完成时间的公平性。
4.  **(可补充其他核心论点)**

---

### **4. 图表与数据解读 (Figures, Tables & Data Interpretation)**

*在此处关联图表文件名与您希望传达的核心信息。*

*   **`6_evaluation/throughput_fat_tree.png`**: 
    *   **核心信息**: 此图表明，在Fat-Tree拓扑下，随着作业数量增加，INARouting的总吞吐量优势愈发明显，最高可比ARO高出X%。
*   **`6_evaluation/runtime_switch_fat_tree.png`**: 
    *   **核心信息**: 此图用于证明我们的启发式算法(`INARouting-Relax`)具有良好的可扩展性，其运行时间远低于最优解算法(`INARouting-Opt`)，且随网络规模增长缓慢。
*   **`Figure_JCT_Validation.png`** (JCT模拟器验证图): 
    *   **核心信息**: 此图用于证明我们的JCT模拟器是精确可靠的，其模拟结果与真实物理环境的测量值高度吻合。
*   **(可补充其他图表的核心解读)** 