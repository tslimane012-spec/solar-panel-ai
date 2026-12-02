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
  return joblib.load('solar_ai_model.pkl')


model = load_model()

# عنوان الصفحة الرئيسي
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

if mode == "بيانات الطقس الحقيقي (Live)":
  city = st.sidebar.text_input("اسم المدينة (باللغة الإنجليزية)", value="Cairo")
  api_key = st.sidebar.text_input(
      "مفتاح OpenWeatherMap API",
      type="password",
      placeholder="أدخل مفتاح API هنا",
  )

  if not api_key:
    st.sidebar.warning(
        "⚠️ يرجى إدخال مفتاح OpenWeatherMap API لجلب الطقس والوقت الحقيقيين."
    )
    temp, clouds = 29.0, 10
    # وقت افتراضي محلي
    now = datetime.datetime.now()
    hour = now.hour + (now.minute / 60.0)
  else:
    # جلب الطقس الحقيقي وحساب الوقت المحلي بدقة بناءً على timezone المدينة
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    try:
      response = requests.get(url)
      data = response.json()
      if response.status_code == 200:
        temp = data["main"]["temp"]
        clouds = data["clouds"]["all"]

        # حساب الوقت المحلي الدقيق للمدينة عبر الـ timezone offset القادم من الـ API
        tz_offset = data.get("timezone", 0)
        utc_now = datetime.datetime.now(datetime.timezone.utc)
        city_time = utc_now + datetime.timedelta(seconds=tz_offset)
        hour = city_time.hour + (city_time.minute / 60.0)

        st.sidebar.success("✅ تم جلب الطقس والوقت الحقيقي بنجاح!")
        st.sidebar.info(
            f"📍 المدينة: {city} \n⏰ الوقت المحلي: {city_time.strftime('%H:%M')} \n🌡️"
            f" الحرارة: {temp}°C \n☁️ السحب: {clouds}%"
        )
      else:
        error_msg = data.get(
            "message", "المدينة غير موجودة أو خطأ في البيانات"
        )
        st.sidebar.error(f"❌ خطأ: {error_msg}")
        temp, clouds = 29.0, 10
        now = datetime.datetime.now()
        hour = now.hour + (now.minute / 60.0)
    except Exception as e:
      st.sidebar.error(f"❌ حدث خطأ في الاتصال: {e}")
      temp, clouds = 29.0, 10
      now = datetime.datetime.now()
      hour = now.hour + (now.minute / 60.0)

  irradiance = 1000 * max(0, 1 - (clouds / 100))

else:
  hour = st.sidebar.slider(
      "ساعة اليوم (Hour)", min_value=6.0, max_value=18.0, value=13.0, step=0.5
  )
  temp = st.sidebar.slider(
      "درجة الحرارة (°C)", min_value=10.0, max_value=45.0, value=32.0, step=0.5
  )
  irradiance = st.sidebar.slider(
      "شدة الإشعاع الشمسي (W/m²)",
      min_value=0.0,
      max_value=1000.0,
      value=900.0,
      step=10.0,
  )

# خوارزمية حساب الزاوية المثالية
angles = np.linspace(0, 90, 91)
best_angle = 0
max_power = -1
predicted_powers = []

# إذا كان الطلب قادماً من شريحة ESP32، أرسل رقم الزاوية المثالية فقط
if st.query_params.get("esp32") == "1":
  st.write(f"{best_angle:.1f}")
  st.stop()
  
  for angle in angles:
    input_data = pd.DataFrame(
        [[hour, temp, irradiance, angle]],
        columns=["Hour", "Temperature", "Irradiance", "Panel_Tilt"],
    )
    predicted_power = model.predict(input_data)[0]
    predicted_powers.append(predicted_power)

    if predicted_power > max_power:
      max_power = predicted_power
      best_angle = angle

# عرض النتائج البارزة في واجهة المستخدم
col1, col2 = st.columns(2)

with col1:
  st.metric(label="✨ الزاوية المثالية المقترحة", value=f"{best_angle:.1f} °")

with col2:
  st.metric(label="⚡ أعلى طاقة متوقعة", value=f"{max_power:.2f} W")

st.markdown("---")

# رسم المنحنى البياني التفاعلي
st.subheader("📊 منحنى إنتاج الطاقة مقابل زاوية اللوح الشمسي")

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
    label=f"Optimal Angle: {best_angle}°",
)
ax.set_title("Power vs. Panel Tilt Angle")
ax.set_xlabel("Panel Tilt Angle (degrees)")
ax.set_ylabel("Power Output (Watts)")
ax.grid(True)
ax.legend()

st.pyplot(fig)