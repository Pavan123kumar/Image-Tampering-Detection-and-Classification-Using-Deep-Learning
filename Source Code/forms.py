from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import DataRequired, Length, EqualTo, Email

class RegistrationForm(FlaskForm):
    """
    Form for registering a new user with validation checks on username, password, and personal details.
    """
    # Username field with a length validator to ensure the username is between 2 and 20 characters.
    username = StringField(
        'Username',
        validators=[DataRequired(), Length(min=2, max=20)],
        render_kw={"placeholder": "Enter your username"}
    )

    # First name field
    firstname = StringField(
        'First Name',
        validators=[DataRequired(), Length(min=1, max=50)],
        render_kw={"placeholder": "Enter your first name"}
    )

    # Last name field
    lastname = StringField(
        'Last Name',
        validators=[DataRequired(), Length(min=1, max=50)],
        render_kw={"placeholder": "Enter your last name"}
    )

    # Email field with email validation
    email = StringField(
        'Email',
        validators=[DataRequired(), Email()],
        render_kw={"placeholder": "Enter your email address"}
    )

    # Phone number field (optional, adjust validators as needed)
    phone_number = StringField(
        'Phone Number',
        validators=[DataRequired(), Length(min=10, max=15)],  # You can adjust this validation for phone number
        render_kw={"placeholder": "Enter your phone number"}
    )

    # Password field with a minimum length of 6 characters to ensure secure passwords.
    password = PasswordField(
        'Password',
        validators=[DataRequired(), Length(min=6)],
        render_kw={"placeholder": "Enter a strong password"}
    )

    # Confirm password field to verify password match
    confirm_password = PasswordField(
        'Confirm Password',
        validators=[DataRequired(), EqualTo('password', message='Passwords must match')],
        render_kw={"placeholder": "Confirm your password"}
    )

    # Submit button to register
    submit = SubmitField('Sign Up')


class LoginForm(FlaskForm):
    """
    Form for users to log in with username and password fields.
    """
    # Username field with DataRequired validator
    username = StringField(
        'Username',
        validators=[DataRequired()],
        render_kw={"placeholder": "Enter your username"}
    )

    # Password field with DataRequired validator
    password = PasswordField(
        'Password',
        validators=[DataRequired()],
        render_kw={"placeholder": "Enter your password"}
    )

    # Submit button to login
    submit = SubmitField('Login')
