import express from "express";
import cors from "cors";
import router from "./routes/Route.js";

const app = express();

app.use(cors({ origin: process.env.FRONTEND_URL || "*" }));
app.use(express.json({ limit: "5mb" }));
app.use("/api", router);

app.get("/", (req, res) => {
  res.send("Server is running");
});

// listen only when running locally
if (!process.env.VERCEL) {
  const port = process.env.PORT || 3000;
  app.listen(port, () => console.log(`Server running at http://localhost:${port}`));
}

export default app;