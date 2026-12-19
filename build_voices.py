import asyncio
import os
import edge_tts

os.makedirs("voices", exist_ok=True)

CLIPS = {
    "en_start": ("en-US-AriaNeural", "Welcome to AI Biomechanical Coach. Let's start your workout."),
    "en_rep": ("en-US-AriaNeural", "Great rep! Keep going."),
    "en_milestone": ("en-US-AriaNeural", "Awesome! Five reps completed."),
    "en_posture": ("en-US-AriaNeural", "Watch your posture. Keep your shoulders level."),
    "fa_start": ("fa-IR-DilaraNeural", "به مربی هوشمند بیومکانیک خوش آمدید. تمرین را شروع می‌کنیم."),
    "fa_rep": ("fa-IR-DilaraNeural", "عالی بود! ادامه بده."),
    "fa_milestone": ("fa-IR-DilaraNeural", "فوق‌العاده است! پنج تکرار کامل شد."),
    "fa_posture": ("fa-IR-DilaraNeural", "فرم بدنت را اصلاح کن. شانه‌هایت را صاف نگه دار."),
}

async def main():
    for name, (voice, text) in CLIPS.items():
        path = os.path.join("voices", f"{name}.mp3")
        print(f"Generating {path}...")
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(path)
    print("All voice clips generated successfully!")

if __name__ == "__main__":
    asyncio.run(main())
