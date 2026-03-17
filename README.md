# AIpet 🐾 | 寵物心律與情緒健康管理平台
**(Pet ECG & Emotion Health Management Platform)**

![Platform](https://img.shields.io/badge/Platform-Android-3DDC84?logo=android&logoColor=white)
![Language](https://img.shields.io/badge/Language-Kotlin-7F52FF?logo=kotlin&logoColor=white)
![AI Models](https://img.shields.io/badge/AI_Model-1D_CNN_%7C_Transformer-FF6F00)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

> **AIpet** 是一個整合穿戴感測、邊緣運算與雲端服務的智慧寵物健康生態系，致力於將生硬的醫療數據轉化為具溫度的日常陪伴，提供經濟、便利且極具親和力的居家寵物照護解決方案。

---

## 專案簡介 (Introduction)

本團隊開發之「AIpet」為一整合穿戴感測、邊緣運算與雲端服務的寵物心律與情緒健康管理平台。為解決犬隻心臟病早期偵測困難與人工判讀耗時之痛點，系統設計專屬輕量裝置，以 500 Hz 擷取 Lead II 高品質心電訊號，經藍牙即時傳輸至手機 App 並同步雲端平台。

核心 AI 採雙階段架構：先以 1D-CNN 模型精準標記 P、QRS、T 波與 R-peak；再提取 13 項心律特徵，並結合本團隊實測建立的資料庫與 PhysioZoo 犬隻資料庫訓練 Transformer 模型，有效辨識 AV block、LBBB 及心肌缺血等異常心律。

為提升照護體驗，App 導入 HRV 分析推估寵物情緒狀態，並創新結合多模態大型語言模型（LLM）。飼主能以直覺的圖文對話方式，即時進行寵物健康諮詢，打造出極具親和力且易用的智慧生態系。

AIpet 打破傳統昂貴、不易取得的 ECG 儀器門檻，讓一般飼主在宅即可便利掌握寵物身心狀態。此經濟實惠的居家產品不僅減輕臨床獸醫負擔，更為預防醫學與遠距智慧醫療提供具高度商業價值（SaaS）的解決方案，使人人受惠。

---

## 核心亮點 (Key Features)

* **醫療級高頻感測**：專屬輕量化穿戴裝置，支援 500 Hz 高取樣率之 Lead II 心電訊號擷取。
* **雙階段 AI 辨識引擎**：
  * **Model I (波形偵測)**：基於 1D-CNN 精準定位 P, QRS, T 波與 R-peak。
  * **Model II (疾病分類)**：基於 Transformer Encoder 架構，精準辨識多種犬隻心律不整疾病。
* **HRV 情緒壓力分析**：透過心率變異度指標，將生理訊號轉化為寵物情緒與壓力狀態的可視化數據。
* **多模態 LLM 智慧助理**：整合大型語言模型，提供飼主圖文即時問答與寵物健康衛教諮詢。

---

## 系統架構 (System Architecture)

1. **Edge Sensor (硬體端)**：穿戴式 ECG 感測器即時收集犬隻生理訊號。
2. **Mobile App (手機端)**：透過 Bluetooth LE 接收數據，進行本地端初步濾波 (Filtering) 與圖表渲染 (Chart Rendering)。
3. **Cloud AI (雲端)**：接收 App 同步之數據，執行 1D-CNN 與 Transformer 模型推論，並回傳疾病分類與 HRV 報告。
4. **Smart Assistant (助理端)**：透過多模態 LLM API 介接，提供自然語言互動。

---

## App 畫面展示 (Screenshots)

| 首頁與設備掃描 (Device Scan) | 即時心電圖 (ECG Chart) | 歷史紀錄與情緒分析 (History & HRV) | LLM 智慧對話 (Smart Chat) |
| :---: | :---: | :---: | :---: |
| <img src="https://via.placeholder.com/200x400.png?text=Device+Scan" width="200"> | <img src="https://via.placeholder.com/200x400.png?text=ECG+Chart" width="200"> | <img src="https://via.placeholder.com/200x400.png?text=History+Record" width="200"> | <img src="https://via.placeholder.com/200x400.png?text=LLM+Chat" width="200"> |

---

## 🛠️ 技術棧 (Tech Stack)

* **Mobile Application**: Kotlin, Android SDK
* **UI & Visualization**: MPAndroidChart (或你實際使用的圖表庫), XML Layouts
* **Bluetooth**: Android BLE API
* **AI & Data processing**: Python, PyTorch/TensorFlow, Pandas (雲端訓練與推論)
* **LLM Integration**: Multimodal LLM API

---

## 其他 (Others)
* Android Studio (推薦最新穩定版)
* Android SDK 支援版本 (Min SDK: 26+)
* 測試實機或帶有藍牙支援的 Android 設備

## Author: Licht
## Copyright: © 2026 AIpet Team. All Rights Reserved. (參與競賽用途)
