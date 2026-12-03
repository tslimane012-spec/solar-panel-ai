import datetime
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# إعدادات صفحة الويب
st.set_page_config(
    page_title="Solar Panel AI Optimizer - Live",
    page_icon="☀️",
    layout="centered",
)


# تحميل نموذج الذكاء الاصطناعي المدرب مسبقاً
@st.cache_resource
def load_model():
  return joblib.load("solar_ai_model.pkl")


model = load_model()

# قراءة مفتاح API من Secrets إن وجد
default_api_key = ""
try:
  if "OPENWEATHER_API_KEY" in st.secrets:
    default_api_key = str(st.secrets["OPENWEATHER_API_KEY"]).strip()
except Exception:
  default_api_key = ""

# التحقق من وضع طلب ESP32
is_esp32_request = str(st.query_params.get("esp32", "")).strip() == "1"

# عنوان الصفحة الرئيسي (يُعرض في واجهة المستخدم العادية)
if not is_esp32_request:
  st.title("☀️ النظام الذكي لتحسين زاوية الألواح الشمسية")
  st.markdown(
      "تدمج هذه اللوحة التفاعلية نموذج **Machine Learning** مع **بيانات الطقس"
      " الحقيقي** لاختيار **الزاوية المثالية** للوح الشمسي بشكل لحظي."
  )
  st.markdown("---")

# لوحة التحكم الجانبية
st.sidebar.header("🎛️ لوحة التحكم والإعدادات")

# اختيار وضع التشغيل
mode = st.sidebar.radio(
    "اختر وضع الإدخال:", ("بيانات الطقس الحقيقي (Live)", "تحكم يدوي (Sliders)")
)

utc_now = datetime.datetime.now(datetime.timezone.utc)
default_hour = float(utc_now.hour + (utc_now.minute / 60.0))

if mode == "بيانات الطقس الحقيقي (Live)":
  city = st.sidebar.text_input("اسم المدينة (باللغة الإنجليزية)", value="Cairo")
  manual_api_key = st.sidebar.text_input(
      "مفتاح OpenWeatherMap API (اختياري إذا كان محفوظاً في Secrets)",
      value=default_api_key,
      type="password",
      placeholder="أدخل مفتاح API هنا",
  )

  active_api_key = manual_api_key.strip() or default_api_key

  if not active_api_key:
    st.sidebar.warning(
        "⚠️ يرجى إضافة OPENWEATHER_API_KEY في Secrets أو إدخال مفتاح"
        " OpenWeatherMap API."
    )
    temp, clouds = 29.0, 10.0
    hour = default_hour
  else:
    clean_city = city.strip() or "Cairo"
    url = (
        f"https://api.openweathermap.org/data/2.5/weather?q={clean_city}"
        f"&appid={active_api_key}&units=metric"
    )
    try:
      response = requests.get(url, timeout=10)
      data = response.json()
      if response.status_code == 200:
        temp = float(data["main"]["temp"])
        clouds = float(data["clouds"]["all"])

        # حساب الوقت المحلي الدقيق للمدينة عبر الـ timezone offset القادم من الـ API
        tz_offset = int(data.get("timezone", 0))
        city_time = utc_now + datetime.timedelta(seconds=tz_offset)
        hour = float(city_time.hour + (city_time.minute / 60.0))

        st.sidebar.success("✅ تم جلب الطقس والوقت الحقيقي بنجاح!")
        st.sidebar.info(
            f"📍 المدينة: {clean_city}\n"
            f"⏰ الوقت المحلي: {city_time.strftime('%H:%M')}\n"
            f"🌡️ الحرارة: {temp}°C\n"
            f"☁️ السحب: {clouds}%"
        )
      else:
        error_msg = data.get(
            "message", "المدينة غير موجودة أو خطأ في البيانات"
        )
        st.sidebar.error(f"❌ خطأ: {error_msg}")
        temp, clouds = 29.0, 10.0
        hour = default_hour
    except Exception as e:
      st.sidebar.error(f"❌ حدث خطأ في الاتصال: {e}")
      temp, clouds = 29.0, 10.0
      hour = default_hour

  irradiance = float(1000.0 * max(0.0, 1.0 - (clouds / 100.0)))

else:
  hour = float(
      st.sidebar.slider(
          "ساعة اليوم (Hour)",
          min_value=6.0,
          max_value=18.0,
          value=13.0,
          step=0.5,
      )
  )
  temp = float(
      st.sidebar.slider(
          "درجة الحرارة (°C)",
          min_value=10.0,
          max_value=45.0,
          value=32.0,
          step=0.5,
      )
  )
  irradiance = float(
      st.sidebar.slider(
          "شدة الإشعاع الشمسي (W/m²)",
          min_value=0.0,
          max_value=1000.0,
          value=900.0,
          step=10.0,
      )
  )

# خوارزمية حساب الزاوية المثالية
angles = np.linspace(0.0, 90.0, 91)
best_angle = 0.0
max_power = float("-inf")
predicted_powers_list = []

for angle in angles:
  input_data = pd.DataFrame(
      [[hour, temp, irradiance, float(angle)]],
      columns=["Hour", "Temperature", "Irradiance", "Panel_Tilt"],
  )
  predicted_power = float(model.predict(input_data)[0])
  predicted_powers_list.append(predicted_power)

  if predicted_power > max_power:
    max_power = predicted_power
    best_angle = float(angle)

predicted_powers = np.array(predicted_powers_list, dtype=float)

# إذا كان الطلب قادماً من ESP32، أعد قيمة الزاوية المثالية فقط وأوقف رسم باقي الواجهة
if is_esp32_request:
  st.text(f"{best_angle:.1f}")
  st.stop()

# عرض النتائج البارزة في واجهة المستخدم
col1, col2 = st.columns(2)

with col1:
  st.metric(label="✨ الزاوية المثالية المقترحة", value=f"{best_angle:.1f} °")

with col2:
  st.metric(label="⚡ أعلى طاقة متوقعة", value=f"{max_power:.2f} W")

st.markdown("---")

# رسم المنحنى البياني التفاعلي
st.subheader("📊 منحنى إنتاج الطاقة مقابل زاوية اللوح الشمسي")

valid_plot = (
    isinstance(angles, np.ndarray)
    and isinstance(predicted_powers, np.ndarray)
    and angles.ndim == 1
    and predicted_powers.ndim == 1
    and len(angles) == len(predicted_powers)
    and len(angles) > 0
    and not np.isnan(predicted_powers).any()
)

if valid_plot:
  fig, ax = plt.subplots(figsize=(10, 4))
  ax.plot(
      angles,
      predicted_powers,
      label="Predicted Power Output",
      color="orange",
      linewidth=2.5,
  )
  ax.axvline(
      x=best_angle,
      color="red",
      linestyle="--",
      label=f"Optimal Angle: {best_angle:.1f}°",
  )
  ax.set_title("Power vs. Panel Tilt Angle")
  ax.set_xlabel("Panel Tilt Angle (degrees)")
  ax.set_ylabel("Power Output (Watts)")
  ax.grid(True)
  ax.legend()

  st.pyplot(fig)
  plt.close(fig)
else:
  st.warning("⚠️ تعذر رسم المنحنى البياني بسبب عدم اكتمال بيانات التنبؤ.")