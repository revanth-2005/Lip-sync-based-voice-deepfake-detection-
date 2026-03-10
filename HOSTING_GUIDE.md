# 🌐 How to Host DeepGuard AI

Since your project uses heavy AI (PyTorch, OpenCV), standard free hosting (like Vercel/Netlify) won't work easily for the **Backend**. However, you can host the **Frontend UI** easily.

---

## Method 1: Netlify (Frontend Only - Easiest Demo) 🏆
**Best for:** Sharing a quick link to show the **UI Design** and **Simulated Demo**.
**Limitation:** This hosts only the *Interface*. The real AI calculation won't run (it will use the built-in simulation mode).

### Steps:
1.  **Go to Netlify Drop**: Open [app.netlify.com/drop](https://app.netlify.com/drop).
2.  **Drag & Drop**: Drag your entire `deepfake-detection` folder onto the page.
3.  **Get Link**: Netlify will instantly generate a `https://...` link.
4.  **Share**: Send this to your teacher/friends. They will see the full UI and animations!

---

## Method 2: Ngrok (Full Project - Recommended for Viva) 🚀
**Best for:** The **Final Viva Presentation**.
**Why:** It connects your powerful laptop to the internet. The *Real AI* works!

### Steps:
1.  **Download Ngrok**: [ngrok.com/download](https://ngrok.com/download)
2.  **Run**: Open terminal, type `ngrok http 5000`.
3.  **Share**: Use the `https://...` link provided.
    *   *Note: Keep `python app.py` running!*

---

## Method 3: Render (Full Cloud Hosting) ☁️
**Best for:** Permanent backend hosting.
**Warning:** High chance of failure on Free Tier due to 500MB size limit (PyTorch is huge).

### Steps:
1.  Push code to **GitHub**.
2.  Create **New Web Service** on [Render.com](https://render.com).
3.  Connect GitHub repo.
4.  **Build Command:** `pip install -r requirements.txt`
5.  **Start Command:** `gunicorn app:app`
