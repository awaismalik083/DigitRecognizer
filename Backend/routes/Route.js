import express from "express";
import { Router } from "express";
import predict_Digit from "../controllers/PredictController.js";
const router = Router();
router.post("/predict", predict_Digit);

export default router;
