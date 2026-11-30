const FLASK_URL = process.env.FLASK_URL || "http://127.0.0.1:8000/predict";

const predict_Digit = async (req, res) => {
  const { image } = req.body;

  if (!image) {
    return res.status(400).json({ error: "No Image provided!" });
  }

  try {
    const response = await fetch(FLASK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image }),
    });

    const data = await response.json();
    res.status(response.status).json(data);
  } catch (err) {
    res.status(502).json({ error: "Prediction service is not running" });
  }
};

export default predict_Digit;