from flask import Flask,render_template,request
app=Flask(__name__)
import joblib as jbl
import numpy as np

model=jbl.load('HPmodel.pkl')

@app.route('/')
def input_form():
    return render_template('form.html')

@app.route('/predict',methods=['Post'])
def prediction():
    area= float(request.form['Area'])
    bedroom= float(request.form['Bedroom'])
    age= float(request.form['Age'])

    feature=np.array([[area,bedroom,age]])
    predicted=model.predict(feature)
    return render_template('form.html',Predicted_text=f'Price in INR : {predicted[0]}')

if __name__=='__main__':
    app.run(debug=True)