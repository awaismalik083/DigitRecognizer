import sharp from 'sharp';
import * as tf from '@tensorflow/tfjs';

const preProcessingImage = async (base64Image) => {
  const base64 = base64Image.replace(/^data:image\/\w+;base64,/, '');
  const buffer = Buffer.from(base64, 'base64');

  const data = await sharp(buffer)
    .flatten({ background: '#ffffff' })
    .grayscale()
    .negate()
    .resize(28, 28)
    .raw()
    .toBuffer();

  return tf.tensor4d(Float32Array.from(data, (v) => v / 255), [1, 28, 28, 1]);
};

export default preProcessingImage;